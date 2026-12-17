"""One shared response-loss and unrestricted generation implementation.

Model loaders, adapter resets, frozen-weight guards and exclusive checkpoints
are reused from the previously validated runtime. There is no model import at
module import time and no gold access in generate().
"""
import math
from pathlib import Path
import time

from ..robustness_expansion_v1.engine import QwenAdapterBackend, write
from .contract import require, parse, visible_count
from .tokens import layout, encode


class OrderedBackend(QwenAdapterBackend):
    def __init__(self, config):
        if config['model']['architecture_family'] == 'hf_causal_lm':
            from ..robustness_expansion_v1.family_backend import FamilyAdapterBackend
            wrapper = FamilyAdapterBackend(config)
            self.backend, self.encoding = wrapper.backend, None
        else:
            super().__init__(config)
        self.layouts = {}

    def clear_layouts(self):
        self.layouts.clear()

    def row_layout(self, row):
        key = (row['prompt'], row['structured_target'])
        if key not in self.layouts:
            self.layouts[key] = layout(self.backend.tokenizer, self.backend.config, *key)
        return self.layouts[key]

    def train_batch(self, rows, *, step):
        b, t = self.backend, self.backend.torch
        require(len(rows) == 4 and 1 <= step <= 600, '600x4 training required')
        layouts = [self.row_layout(row) for row in rows]
        ids, mask = b._padded([r['input_ids'] for r in layouts])
        rate = 1e-4*min(1., step/20)
        b.model.train()
        try:
            for group in b.optimizer.param_groups:
                group['lr'] = rate
            b.optimizer.zero_grad(set_to_none=True)
            with b._context():
                hidden = b.backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
                selected = t.cat([hidden[i, r['target_positions']] for i, r in enumerate(layouts)])
                logits = b.head(selected).float()
            targets = t.tensor([v for r in layouts for v in r['target_ids']], device=logits.device)
            losses = t.nn.functional.cross_entropy(logits, targets, reduction='none')
            cursor, means = 0, []
            for value in layouts:
                n = value['supervised_tokens']
                means.append(losses[cursor:cursor+n].mean())
                cursor += n
            loss = t.stack(means).mean()
            require(bool(t.isfinite(loss)), 'nonfinite response loss')
            loss.backward()
            params = [p for _, p in b.lora]
            require(all(p.grad is not None and bool(t.isfinite(p.grad).all()) for p in params), 'missing/nonfinite adapter gradient')
            norm = t.nn.utils.clip_grad_norm_(params, b.max_grad_norm, error_if_nonfinite=True)
            b.optimizer.step()
            return {'loss': float(loss.detach()), 'grad_norm': float(norm), 'learning_rate': rate,
                    'examples': 4, 'optimizer_updates': 1, 'supervised_response_tokens': cursor,
                    'supervised_tokens_by_example': [r['supervised_tokens'] for r in layouts],
                    'loss_normalization': 'mean_tokens_within_response_then_mean4_questions',
                    'prompt_labels': 0, 'EOS_labels': 0}
        finally:
            b.model.eval()

    def _generation_inputs(self, prompts):
        b, t = self.backend, self.backend.torch
        tokens = [b.encode(prompt, 'R0') for prompt in prompts]
        b._validate_batch(tokens, generated=64)
        width = max(map(len, tokens))
        ids = t.full((len(tokens), width), b.pad, dtype=t.long, device=next(b.model.parameters()).device)
        mask = t.zeros_like(ids)
        for i, values in enumerate(tokens):
            ids[i, -len(values):] = t.tensor(values, device=ids.device)
            mask[i, -len(values):] = 1
        return ids, mask, tokens

    def generate(self, prompts, recipe, *, fixed64=False):
        """Read only literal visible prompts; never query targets or oracle data.

        Four independent full-vocabulary greedy trajectories, with individual
        grammar-completion/EOS/64-token stopping. The grammar supplies no
        output tokens and does not constrain logits. fixed64 is engineering
        throughput only; it never writes a scientific observation.
        """
        from transformers import StoppingCriteria, StoppingCriteriaList
        require(1 <= len(prompts) <= 4 and all(isinstance(p, str) for p in prompts), 'one to four visible prompts required')
        b, t = self.backend, self.backend.torch
        ids, mask, original = self._generation_inputs(prompts)
        width = ids.shape[1]
        require(recipe=='direct_B', 'only V2 direct outputs allowed')
        counts = [None]*len(prompts)
        finished_at = [None]*len(prompts)
        class Completion(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                for i, seq in enumerate(input_ids):
                    if finished_at[i] is None:
                        text = b.tokenizer.decode(seq[width:].tolist(), skip_special_tokens=False)
                        if parse(text, recipe, counts[i])['status'] == 'complete':
                            finished_at[i] = input_ids.shape[1]-width
                return t.tensor([v is not None for v in finished_at], device=input_ids.device, dtype=t.bool)
        b.model.eval()
        kwargs = {'input_ids': ids, 'attention_mask': mask, 'do_sample': False, 'num_beams': 1,
                  'max_new_tokens': 64, 'use_cache': True, 'logits_to_keep': 1,
                  'return_dict_in_generate': False, 'output_scores': False,
                  'pad_token_id': b.pad, 'bos_token_id': b.bos, 'eos_token_id': b.eos,
                  'repetition_penalty': 1., 'temperature': 1., 'top_p': 1., 'top_k': 0}
        if fixed64:
            kwargs['min_new_tokens'] = 64
        else:
            kwargs['stopping_criteria'] = StoppingCriteriaList([Completion()])
        start = time.monotonic()
        with t.inference_mode(), b._context():
            output = b.model.generate(**kwargs)
        t.cuda.synchronize()
        elapsed = time.monotonic()-start
        require(output.shape[0] == len(prompts) and bool(t.equal(output[:, :width], ids)), 'generation changed its input prefix')
        records = []
        eos = set(b.eos)
        for i, seq in enumerate(output):
            raw = seq[width:].tolist()
            if finished_at[i] is not None:
                chosen = raw[:finished_at[i]]
                reason = 'complete_registered_response'
            else:
                ends = [k for k, value in enumerate(raw) if value in eos]
                chosen = raw[:ends[0]] if ends else raw
                reason = 'native_EOS' if ends else 'max64'
            text = b.tokenizer.decode(chosen, skip_special_tokens=False)
            records.append({'raw_response': text, 'output_token_ids': chosen,
                            'raw_batch_output_token_ids': raw, 'generated_tokens': len(chosen),
                            'parsed': parse(text, recipe, counts[i]), 'finish_reason': reason,
                            'input_tokens': len(original[i]), 'maximum_new_tokens': 64,
                            'greedy': True, 'native_thinking_mode': False, 'format_scaffold': False,
                            'gold_oracle_values_supplied_as_input': False,
                            'batch_wall_seconds': elapsed, 'batch_size': len(prompts)})
        return records


def engineering(package, wrapper, output, deadline):
    """Discarded diagnostics, exact reset, full64 throughput and save/restore.

    Training material alone chooses engineering cases. No test accuracy is
    inspected for resource admission, batch size, seeds or recipe selection.
    """
    from ..robustness_expansion_v1.gpu_engineering import parity
    folder = Path(output)/'engineering'; folder.mkdir(exist_ok=False)
    b, t = wrapper.backend, wrapper.backend.torch
    run = package['run']; recipe = run['recipe']
    initial = wrapper.start_run(run)
    snapshot = wrapper.save(folder/'initial_diagnostic.pt')
    lengths = {}
    def tokens(row):
        if row['prompt'] not in lengths:
            lengths[row['prompt']] = len(b.encode(row['prompt'], 'R0'))
        return lengths[row['prompt']]
    batches = sorted(enumerate(run['batches']), key=lambda item: (-max(map(tokens, item[1])), item[0]))[:3]
    rows = [r for _, batch in batches for r in batch]
    checks, _ = parity(wrapper, rows[:4])
    write(folder/'forward_parity.json', {'checks': checks})
    require(all(v['passed'] for v in checks), 'standard/manual forward numerical parity failed')
    # Prefix mask and every predicted label are model generated. Check batching
    # against individual greedy trajectories before any scientific updates.
    prompts = [r['prompt'] for r in rows[:4]]
    one = [wrapper.generate([p], recipe)[0] for p in prompts]
    four = wrapper.generate(prompts, recipe)
    comparisons = [{'prompt_sha256': rows[i]['prompt_sha256'], 'identical_output_token_ids': a['output_token_ids'] == c['output_token_ids']}
                   for i, (a, c) in enumerate(zip(one, four))]
    write(folder/'generation_batch_parity.json', {'checks': comparisons, 'single': one, 'batched': four})
    # BF16 batching can change long greedy trajectories. Record that sensitivity
    # without selecting a decoding recipe from its outputs: every scientific
    # arm uses the same pre-registered batch4 and evaluation ordering.
    t.cuda.reset_peak_memory_stats()
    step_times = []
    for n, (index, batch) in enumerate(batches, 1):
        require(time.monotonic()+180 < deadline, 'finite engineering margin exceeded')
        t.cuda.synchronize(); start = time.monotonic()
        value = wrapper.train_batch(batch, step=n)
        t.cuda.synchronize()
        step_times.append(time.monotonic()-start)
        write(folder/f'diagnostic_step{n}.json', {'batch_index': index, 'seconds': step_times[-1], **value})
    require(b.fingerprint() != snapshot['fingerprint'] and wrapper.base_unchanged(), 'diagnostic learning/base guard failed')
    trained = wrapper.save(folder/'diagnostic_final.pt')
    throughput = wrapper.generate(prompts, recipe, fixed64=True)
    require(all(len(r['raw_batch_output_token_ids']) == 64 for r in throughput), 'full64 generation benchmark incomplete')
    b.load_adapter(folder/'initial_diagnostic.pt', fingerprint=snapshot['fingerprint'], sha256=snapshot['sha256'])
    restored, _ = parity(wrapper, rows[:4])
    again = wrapper.start_run(run)
    require(again['fingerprint'] == initial['fingerprint'] == snapshot['fingerprint'] and
            not b.optimizer.state and wrapper.base_unchanged() and all(v['passed'] for v in restored), 'initialization/optimizer restore failed')
    require([wrapper.generate([p], recipe)[0]['output_token_ids'] for p in prompts] == [r['output_token_ids'] for r in one],
            'save/restore changed unrestricted greedy engineering outputs')
    elapsed = throughput[0]['batch_wall_seconds']
    # Longest visible evaluation shape, neutral engineering input of equal or greater length.
    # Do not generate any response to a test question before checkpoint enrollment.
    from ..acl_scope_v2.offline import read as readv2
    max_len = readv2(Path(output).parents[2]/'hf/status.json')['max_tokens']
    neutral = 'This is a length check.'
    while len(b.encode(neutral, 'R0')) < max_len:
        neutral += ' a' * (max_len-len(b.encode(neutral,'R0')))
    longest = wrapper.generate([neutral]*4,recipe,fixed64=True)
    require(all(len(r['raw_batch_output_token_ids'])==64 for r in longest),'longest batch did not complete')
    worst_eval_seconds = longest[0]['batch_wall_seconds']
    forecast = 1.5*(max(step_times[1:])*len(run['batches']) + max(elapsed,worst_eval_seconds)*math.ceil(len(package['evaluation_requests'])/4)) + 300
    total = t.cuda.get_device_properties(0).total_memory
    peak = t.cuda.max_memory_allocated()
    receipt = {'status': 'passed' if forecast < deadline-time.monotonic() and peak < .95*total else 'failed',
               'initial_fingerprint': initial['fingerprint'], 'restored_fingerprint': again['fingerprint'],
               'diagnostic_initial_checkpoint': snapshot, 'diagnostic_final_checkpoint': trained,
               'actual_diagnostic_updates': 3, 'scientific_updates': 0, 'all_diagnostics_discarded': True,
               'fresh_optimizer_after_restore': not bool(b.optimizer.state), 'step_seconds': step_times,
               'full64_batch4_seconds': elapsed, 'longest_shape_seconds':worst_eval_seconds, 'registered_generation_rows': len(package['evaluation_requests']),
               'remaining_forecast_seconds': forecast, 'remaining_native_seconds': deadline-time.monotonic(),
               'peak_allocated_bytes': peak, 'peak_reserved_bytes': t.cuda.max_memory_reserved(),
               'device_total_bytes': total, 'used_test_accuracy': False,
               'loss': package['loss'], 'batch_parity_checks': comparisons}
    write(folder/'admission.json', receipt)
    require(receipt['status'] == 'passed', 'full training/generation time or memory admission failed')
    return receipt
