"""Portable run on one allocated 80 GB-class GPU: audit first-token scoring, then paired full generation.

Does not train, download, submit or resume jobs.
"""
from datetime import datetime, timezone
import argparse
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from answer_parser import parse_answer
from runtime_common import canonical, check_runtime, read, tokenize_all, write


class DeadlineReached(RuntimeError):
    pass


def append(path, row):
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())


def compare_logits(a, b, torch):
    diff = float((a-b).abs().max())
    return {'max_abs_error': diff, 'top1_equal': int(a.argmax()) == int(b.argmax()),
            'binary_equal': bool(a[1802] >= a[3721]) == bool(b[1802] >= b[3721]),
            'passed': diff <= 1e-5 and int(a.argmax()) == int(b.argmax())
                      and bool(a[1802] >= a[3721]) == bool(b[1802] >= b[3721])}


def score(logits, tokenizer, torch):
    logp = logits.log_softmax(-1)
    top = torch.topk(logp, 8)
    return {'prediction': int(logits[1802] >= logits[3721]),
            'logp_false': float(logp[3721]), 'logp_true': float(logp[1802]),
            'answer_mass': float(logp[[3721, 1802]].exp().sum()),
            'top_token_id': int(logits.argmax()),
            'top_tokens': [{'id': int(i), 'text': tokenizer.decode([int(i)], skip_special_tokens=False),
                            'logp': float(p)} for p, i in zip(top.values, top.indices)]}


def finish_reason(tokens, eos, maximum, deadline_hit):
    if tokens and tokens[-1] in eos:
        return 'stop'
    if deadline_hit:
        return 'deadline'
    return 'length' if len(tokens) >= maximum else 'missing_stop'


def main(root, results, seconds):
    protocol = read(root / 'protocol.json')
    if not 300 <= seconds <= protocol['max_GPU_seconds']:
        raise ValueError('Use an authorized time limit of 300 to 43200 seconds.')
    results.mkdir(exist_ok=False)
    status = {'schema': 'portable-full-rule-v1', 'status': 'running',
              'started_UTC': datetime.now(timezone.utc).isoformat(),
              'generation_rows': 0, 'score_rows': 0, 'model_loads': 0, 'training_steps': 0}
    write(results/'run_status.json', status)
    try:
        remaining = seconds
        deadline = time.monotonic() + remaining - 100
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(DeadlineReached('allocation soft deadline')))
        signal.setitimer(signal.ITIMER_REAL, remaining-60)
        versions = check_runtime(protocol)
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
        from peft import LoraConfig, get_peft_model
        from modeling import _build_model, _text_parts, text_lora_targets
        if torch.cuda.device_count() != 1:
            raise ValueError('exactly one visible GPU required')
        props = torch.cuda.get_device_properties(0)
        if (not any(name in props.name for name in ('A100','H200')) or props.major not in (8,9)
                or props.total_memory < 80000*1024**2):
            raise ValueError('candidate A100/H200 with80GB-class memory and supported compute required')
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = _build_model(protocol['model_config'], trainable=False, create_adapter=False)
        model.eval()
        status['model_loads'] = 1
        if any('lora_' in name for name, _ in model.named_parameters()):
            raise ValueError('primary model unexpectedly has adapters')
        if 'logits_to_keep' not in inspect.signature(model.forward).parameters:
            raise ValueError('last-logit forward required')
        write(results/'model_loading.json', {'loading_info': model._cdpg_loading_info,
              'dense_audit': model._cdpg_dense_bf16_audit, 'task_SFT_applied': False})
        cases, encoded = tokenize_all(root, tokenizer, protocol)
        config = protocol['model_config']['model']
        eos = config['eos_token_ids']

        def ensure_time(seconds=30):
            if time.monotonic()+seconds >= deadline:
                raise DeadlineReached('insufficient remaining allocation')

        def tensors(ids):
            ids = torch.tensor([ids], dtype=torch.long, device='cuda:0')
            return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}

        def forward(ids, manual=False):
            ensure_time()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                inputs = tensors(ids)
                if manual:
                    backbone, head = _text_parts(model)
                    hidden = backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
                    logits = head(hidden[:, -1, :])[0].float()
                else:
                    logits = model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1].float()
                if logits.ndim != 1 or not torch.isfinite(logits).all():
                    raise ValueError('invalid logits')
                return logits.cpu()

        class DeadlineStop(StoppingCriteria):
            hit = False
            def __call__(self, input_ids, scores, **kwargs):
                self.hit = time.monotonic() >= deadline
                return torch.full((input_ids.shape[0],), self.hit, device=input_ids.device, dtype=torch.bool)

        def generate(ids, seed, greedy=False):
            ensure_time()
            decoding = dict(protocol['decoding'])
            if greedy:
                decoding.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=1)
            gen = GenerationConfig(**decoding, eos_token_id=eos, pad_token_id=config['pad_token_id'],
                bos_token_id=config['bos_token_id'], use_cache=True, return_dict_in_generate=True, output_scores=False)
            timer = DeadlineStop()
            start = time.monotonic()
            with torch.random.fork_rng(devices=[0]), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                inputs = tensors(ids)
                result = model.generate(**inputs, generation_config=gen, logits_to_keep=1,
                    stopping_criteria=StoppingCriteriaList([timer]))
                sequence = result.sequences[0].tolist()
            if sequence[:len(ids)] != ids or len(sequence) <= len(ids):
                raise ValueError('generation returned changed prefix or no output')
            tokens = sequence[len(ids):]
            return {'text': tokenizer.decode(tokens, skip_special_tokens=False), 'token_ids': tokens,
                    'input_tokens': len(ids), 'output_tokens': len(tokens),
                    'elapsed_seconds': time.monotonic()-start,
                    'finish_reason': finish_reason(tokens, eos, decoding['max_new_tokens'], timer.hit)}

        sentinels = [r for r in cases if r['family_id'] == 'test-new-000']
        if len(sentinels) != 16:
            raise ValueError('engineering sentinel coverage differs')
        engineering = {'status': 'running', 'sentinel_ids': [r['id'] for r in sentinels], 'checks': []}
        pure = {}
        def replicate(row):
            first = forward(encoded[row['id'], 'R0']['ids'])
            manual = forward(encoded[row['id'], 'R0']['ids'], manual=True)
            parity = compare_logits(first, manual, torch)
            append(results/'score_replication.jsonl', {'id': row['id'], 'target': row['target'],
                'standard': score(first, tokenizer, torch), 'manual': score(manual, tokenizer, torch),
                'historical': row['historical_score'], 'parity': parity})
            status['score_rows'] += 1
            if not parity['passed']:
                raise ValueError('manual vs standard scoring differs; abort generation for diagnosis')
            if row in sentinels:
                pure[row['id']] = first
        for row in sentinels:
            replicate(row)
        base_versions = {name: (p.data_ptr(), p._version) for name, p in model.named_parameters()}
        targets = text_lora_targets(model)
        model = get_peft_model(model, LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'],
            lora_dropout=0.0, target_modules=targets, bias='none', task_type='CAUSAL_LM'))
        model.requires_grad_(False)
        model.eval()
        lora_b = [p for name, p in model.named_parameters() if 'lora_B' in name]
        if not lora_b or any(torch.count_nonzero(p).item() for p in lora_b):
            raise ValueError('new LoRA B matrices are not zero')
        for row in sentinels:
            parity = compare_logits(pure[row['id']], forward(encoded[row['id'], 'R0']['ids']), torch)
            engineering['checks'].append({'id': row['id'], 'kind': 'pure_vs_zero_lora', **parity})
            write(results/'engineering.json', engineering)
        model = model.unload()
        model.eval()
        if (any('lora_' in name for name, _ in model.named_parameters())
                or base_versions != {name: (p.data_ptr(), p._version) for name, p in model.named_parameters()}):
            raise ValueError('base changed or adapters remain after unload')
        for row in sentinels:
            ids = encoded[row['id'], 'R0']['ids']
            parity = compare_logits(pure[row['id']], forward(ids), torch)
            first = generate(ids, row['generation_seed'], greedy=True)
            greedy_equal = first['token_ids'][0] == int(pure[row['id']].argmax())
            engineering['checks'].append({'id': row['id'], 'kind': 'restored_and_greedy', **parity,
                'greedy_first_token': first['token_ids'][0], 'greedy_equal': greedy_equal,
                'passed': parity['passed'] and greedy_equal})
            write(results/'engineering.json', engineering)
        engineering['status'] = 'passed' if all(r['passed'] for r in engineering['checks']) else 'failed'
        write(results/'engineering.json', engineering)
        if engineering['status'] != 'passed':
            raise ValueError('engineering parity failed; generation held for diagnosis')
        for row in cases:
            if row['id'] not in pure:
                replicate(row)
        # A fixed, balanced prefix is measured once and retained in the primary
        # data. Only durations enter admission; no answer or correctness is read.
        durations = []
        for index, row in enumerate(cases):
            ensure_time(60)
            modes = ('R0', 'R2') if index % 2 == 0 else ('R2', 'R0')
            pair_seconds = 0.0
            for mode in modes:
                token = encoded[row['id'], mode]
                output = generate(token['ids'], row['generation_seed'])
                record = {k: row[k] for k in ('id', 'target', 'rule', 'role', 'family_id', 'prompt_sha256')}
                record.update(mode=mode, seed=row['generation_seed'], **output,
                    rendered_utf8_sha256=token['rendered_utf8_sha256'], token_ids_sha256=token['token_ids_sha256'],
                    parsed=parse_answer(output['text'], mode, output['finish_reason']))
                append(results/'generation.jsonl', record)
                status['generation_rows'] += 1
                pair_seconds += output['elapsed_seconds']
                write(results/'run_status.json', status)
                if output['finish_reason'] == 'deadline':
                    raise DeadlineReached('token-level deadline reached')
            durations.append(pair_seconds)
            if index == 15:
                estimate = 1.25*sum(durations)/16*(len(cases)-16)+120
                admitted = estimate < deadline-time.monotonic()
                write(results/'throughput_admission.json', {'passed': admitted, 'prefix_pairs': 16,
                    'mean_pair_seconds': sum(durations)/16, 'safety_factor': 1.25,
                    'estimated_remaining_seconds': estimate, 'available_seconds': deadline-time.monotonic(),
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'GPU_type': props.name, 'answer_content_used': False, 'prefix_outputs_retained_in_fixed_denominator': True})
                if not admitted:
                    raise DeadlineReached('full-panel engineering throughput estimate exceeds remaining cap')
        status['status'] = 'complete'
    except DeadlineReached as exc:
        status.update(status='incomplete_deadline_or_admission', reason=str(exc))
    except Exception as exc:
        status.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        (results/'error.txt').write_text(traceback.format_exc(), encoding='utf8')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        status['finished_UTC'] = datetime.now(timezone.utc).isoformat()
        write(results/'run_status.json', status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        # Avoid asynchronous CUDA teardown extending an otherwise finished run.
        sys.stdout.flush()
        sys.stderr.flush()
    return 0 if status['status'] == 'complete' else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Portable paired generation on one preallocated GPU")
    parser.add_argument('--out', type=Path, required=True, help='New results directory')
    parser.add_argument('--seconds', type=int, required=True, help='Time available within your allocation')
    args = parser.parse_args()
    sys.exit(main(Path(__file__).resolve().parents[1], args.out.resolve(), args.seconds))
