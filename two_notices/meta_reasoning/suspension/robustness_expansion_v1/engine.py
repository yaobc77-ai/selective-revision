"""One material contract and result writer for matched rule-revision runs.

The reusable orchestration is CPU-testable. Neural imports occur only inside
the explicitly selected, scheduler-bound backend. Unsupported modes fail.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from ..rule_revision_composition_v3.common import digest


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    tmp.replace(path)


def append(path, row):
    with Path(path).open('a', encoding='utf8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        handle.flush()
        os.fsync(handle.fileno())


def _registration(package, requests):
    return {'run_metadata': {k: v for k, v in package['run'].items() if k != 'batches'},
            'model_id': package['backend_config']['model']['model_id'],
            'train_mode': package['train_mode'], 'loss_mode': package['loss_mode'],
            'block': package['block'], 'source_binding': package.get('_source_binding', {}),
            'evaluation_requests': requests}


def register_run(package, output, *, fixture, mode='first_token', requests=None):
    """Freeze the complete panel before runtime checks or model initialization.

    The native allocation gate is the caller's responsibility. A killed loader
    leaves a loading status and all-missing metrics that aggregation can retain.
    This never resumes or overwrites an existing attempt.
    """
    validated = validate_material(package)
    if type(fixture) is not bool or mode not in ('first_token', 'direct_gen', 'cot_gen'):
        raise ValueError('explicit fixture flag and supported evaluation mode required')
    if not fixture and not package.get('_source_binding', {}).get('material_sha256'):
        raise ValueError('verified source binding required for genuine model execution')
    requests = package['evaluation_requests'] if requests is None else requests
    from .metrics import summarize
    metrics = summarize(requests, [])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    run = package['run']
    state = {'schema': 'robustness-run-status-v1', 'status': 'loading', 'fixture': fixture,
             'mode': mode, 'run_id': run['run_id'], 'completed_steps': 0,
             'registered_steps': 600 if mode == 'first_token' else 0,
             'registered_evaluations': len(requests), 'registered': len(requests),
             'completed': 0, 'model_updates': 0,
             'started_UTC': datetime.now(timezone.utc).isoformat(), 'material': validated}
    metrics.update(fixture=fixture, run_id=run['run_id'], evaluation_mode=mode,
                   execution_status='loading')
    write(output/'registration.json', _registration(package, requests))
    write(output/'metrics.json', metrics)
    write(output/'run_status.json', state)
    return state


def activate_run(package, output, *, fixture, mode='first_token', requests=None, registered=False):
    """Start only a new registration or the untouched registration just created."""
    output = Path(output)
    requests = package['evaluation_requests'] if requests is None else requests
    if registered:
        registration = json.loads((output/'registration.json').read_text(encoding='utf8'))
        state = json.loads((output/'run_status.json').read_text(encoding='utf8'))
        if (registration != _registration(package, requests)
                or state['fixture'] is not fixture or state['mode'] != mode
                or state['status'] != 'loading' or state['completed_steps'] != 0
                or state['completed'] != 0
                or any((output/name).exists() for name in
                       ('eval.jsonl', 'training.jsonl', 'initial.pt', 'final.pt'))):
            raise ValueError('only the matching untouched loading registration may continue')
    else:
        state = register_run(package, output, fixture=fixture, mode=mode, requests=requests)
    state['status'] = 'running'
    write(output/'run_status.json', state)
    return state


def record_failure(output, exc, *, state=None):
    """Retain loader/runtime/interrupt failures using durable registered outputs."""
    output = Path(output)
    registration = json.loads((output/'registration.json').read_text(encoding='utf8'))
    if state is None:
        state = json.loads((output/'run_status.json').read_text(encoding='utf8'))
    state.update(status='failed_or_incomplete', error=f'{type(exc).__name__}: {exc}',
                 finished_UTC=datetime.now(timezone.utc).isoformat())
    # Write failure status first so a secondary summary error cannot leave success.
    write(output/'run_status.json', state)
    records = []
    if (output/'eval.jsonl').exists():
        records = [json.loads(s) for s in (output/'eval.jsonl').read_text(encoding='utf8').splitlines()]
    from .metrics import summarize
    metrics = summarize(registration['evaluation_requests'], records)
    if (output/'metrics.json').exists():
        prior = json.loads((output/'metrics.json').read_text(encoding='utf8'))
        for key in ('decoding', 'native_thinking_mode', 'intermediate_text_saved',
                    'intermediate_correctness_scored'):
            if key in prior:
                metrics[key] = prior[key]
    metrics.update(fixture=state['fixture'], run_id=state['run_id'],
                   evaluation_mode=state['mode'], execution_status=state['status'])
    state['completed'] = metrics['completion']['attempted_rows']
    write(output/'metrics.json', metrics)
    write(output/'run_status.json', state)
    return state


def validate_material(package):
    if package.get('schema') not in ('robustness-run-material-v1','robustness-method-material-v1'):
        raise ValueError('unknown run material schema')
    run = package['run']
    encoding = run['label_encoding']['boolean_to_answer']
    if set(encoding) != {'0', '1'} or len(set(encoding.values())) != 2:
        raise ValueError('explicit one-to-one answer mapping required')
    batch_size = 4
    if package['schema'] == 'robustness-method-material-v1':
        from .method_materials import validate
        validate(package)
        batch_size = 8
    if len(run['batches']) != 600 or any(len(b) != batch_size for b in run['batches']):
        raise ValueError('fixed600-step registered batch contract required')
    if type(run['seed']) is not int or run['seed'] < 0:
        raise ValueError('registered seed required')
    if 'initialization_seed' in run and run['initialization_seed'] != run['seed']:
        raise ValueError('initialization seed differs from registered run seed')
    train = [r for b in run['batches'] for r in b]
    if len({r['sample_id'] for r in train}) != len(train):
        raise ValueError('unique training presentation identities required')
    evaluation = package['evaluation_requests']
    if not evaluation or len({r['id'] for r in evaluation}) != len(evaluation):
        raise ValueError('unique nonempty evaluation registration required')
    if {r['family_id'] for r in train} & {r['family_id'] for r in evaluation}:
        raise ValueError('training/evaluation family identity overlap')
    for row in train+evaluation:
        if 'seed' in row and row['seed'] != run['seed']:
            raise ValueError('row seed differs from registered run seed')
        if row['condition'] not in ('B0', 'N0', 'N1', 'FNEW'):
            raise ValueError('unknown registered condition')
        if (row['run_id'] != run['run_id'] or type(row['target']) is not int
                or row['target'] not in (0, 1) or row['boolean_target'] != row['target']
                or row['answer_text'] != encoding[str(row['target'])]
                or row['prompt_sha256'] != digest(row['prompt'])
                or row['label_encoding'] != run['label_encoding']['name']):
            raise ValueError('material semantics, encoding or hash mismatch')
        expected = row['new_target'] if row['condition'] in ('N1', 'FNEW') else row['old_target']
        if row['target'] != expected:
            raise ValueError('old/new condition gold mismatch')
    for step, batch in enumerate(run['batches'], 1):
        if any(row['step'] != step or row['slot'] != slot for slot, row in enumerate(batch)):
            raise ValueError('training positions are not canonical')
    from .metrics import summarize
    summarize(evaluation, [])  # Validate every metric denominator before loading/training.
    return {'run_id': run['run_id'], 'train_presentations': len(train),
            'evaluation_queries': len(evaluation), 'encoding': encoding,
            'training_families': len({r['family_id'] for r in train}),
            'evaluation_families': len({r['family_id'] for r in evaluation})}


def evaluate(package, backend, output, check_time=lambda: None):
    from .metrics import summarize
    records = []
    for row in package['evaluation_requests']:
        check_time()
        score = backend.score(row)
        if set(score) & {'id', 'run_id', 'target', 'status', 'prompt_sha256'}:
            raise ValueError('backend score cannot overwrite authoritative record metadata')
        if (type(score.get('prediction')) is not int or score['prediction'] not in (0, 1)
                or any(not math.isfinite(score[k]) or score[k] > 0 for k in ('logp_semantic_false', 'logp_semantic_true'))):
            raise ValueError('invalid encoding-aware score')
        expected = int(score['logp_semantic_true'] >= score['logp_semantic_false'])
        if score['prediction'] != expected:
            raise ValueError('decoded prediction differs from semantic label likelihoods')
        mass = math.exp(score['logp_semantic_false'])+math.exp(score['logp_semantic_true'])
        if mass > 1.00001:
            raise ValueError('candidate probabilities exceed full-vocabulary probability mass')
        if 'answer_mass' in score and (type(score['answer_mass']) not in (int, float)
                or not math.isfinite(score['answer_mass']) or abs(score['answer_mass']-mass) > 1e-5):
            raise ValueError('reported answer mass differs from semantic likelihoods')
        record = {'id': row['id'], 'run_id': row['run_id'], 'target': row['target'],
                  'prediction': score['prediction'], 'status': 'complete',
                  'prompt_sha256': row['prompt_sha256'], **score}
        append(output/'eval.jsonl', record)
        records.append(record)
    metrics = summarize(package['evaluation_requests'], records)
    metrics.update(fixture=backend.fixture, evaluation_mode='first_token',
                   label_encoding=package['run']['label_encoding'],
                   run_id=package['run']['run_id'], training_mode=package['train_mode'],
                   loss_mode=package['loss_mode'], block=package['block'],
                   seed=package['run']['seed'], rule=package['run']['rule'])
    write(output/'metrics.json', metrics)
    return metrics


def run_one(package, backend, output, *, deadline=None, registered=False):
    """The same complete-opportunity writer is used for every science condition."""
    validate_material(package)
    if package['train_mode'] != 'lora' or (package['loss_mode'] != 'erm'
            and getattr(backend,'loss_mode',None) != package['loss_mode']):
        raise NotImplementedError('explicit backend matching the registered LoRA objective required')
    binding = package.get('_source_binding', {})
    output = Path(output)
    run = package['run']
    state = activate_run(package, output, fixture=backend.fixture, registered=registered)
    def check_time():
        if deadline is not None and time.monotonic()+90 >= deadline:
            raise TimeoutError('allocation stopping margin reached')
    try:
        check_time()
        initial = backend.start_run(run)
        if not initial.get('fresh_optimizer') or not initial.get('fresh_adapter'):
            raise ValueError('fresh matched training state required')
        append(output/'events.jsonl', {'event': 'run_started', 'receipt': initial})
        backend.check_boundaries(package)
        initial_checkpoint = backend.save(output/'initial.pt')
        write(output/'initial_checkpoint.json', {**initial_checkpoint, 'run_id': run['run_id'],
            'source_binding': binding, 'label_encoding': run['label_encoding'],
            'checkpoint_stage': 'initial', 'completed_steps': 0})
        for step, batch in enumerate(run['batches'], 1):
            check_time()
            before = time.monotonic()
            result = backend.train_batch(batch, step=step)
            skip = (package['schema'] == 'robustness-method-material-v1'
                    and result.get('skip_optimizer_all_raw_zero') is True
                    and result.get('optimizer_updates') == 0
                    and result.get('actual_parameter_update') is False)
            if (result.get('optimizer_updates') != 1 and not skip) or not math.isfinite(result['loss']):
                raise ValueError('one finite actual update required per registered step')
            append(output/'training.jsonl', {'step': step, 'elapsed_seconds': time.monotonic()-before, **result})
            state['completed_steps'] = step
            state['model_updates'] += result['optimizer_updates']
            if step % 20 == 0:
                write(output/'run_status.json', state)
        final = backend.save(output/'final.pt')
        if final['fingerprint'] == initial_checkpoint['fingerprint']:
            raise ValueError('training produced no saved parameter change')
        if not backend.base_unchanged():
            raise ValueError('frozen backbone changed')
        write(output/'final_checkpoint.json', {**final, 'run_id': run['run_id'],
            'source_binding': binding, 'label_encoding': run['label_encoding'],
            'checkpoint_stage': 'final', 'completed_steps': state['completed_steps'],
            'actual_optimizer_updates': state['model_updates'],
            'parameter_changed': True, 'base_unchanged': True})
        evaluate(package, backend, output, check_time)
        state.update(status='complete', final_fingerprint=final['fingerprint'],
                     completed=len(package['evaluation_requests']))
    except BaseException as exc:
        record_failure(output, exc, state=state)
        raise
    finally:
        state['finished_UTC'] = datetime.now(timezone.utc).isoformat()
        write(output/'run_status.json', state)
    return state


class QwenAdapterBackend:
    """Reuse the verified Qwen loader, parameter reset and last-token head path."""
    fixture = False

    def __init__(self, config):
        if not os.environ.get('JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise PermissionError('BU SCC allocation must be verified before constructing the backend')
        from ..rule_revision_composition_v3.backend import Backend
        self.backend = Backend.from_config(config)
        self.encoding = None

    def start_run(self, run):
        b = self.backend
        mapping = run['label_encoding']['boolean_to_answer']
        self.encoding = mapping
        ids = {gold: b.word_id(label) for gold, label in mapping.items()}
        if len(set(ids.values())) != 2:
            raise ValueError('label tokens collide')
        # Backend.train_batch validates THESE bound IDs; it does not rederive
        # truth from the spelling. Both labels and evaluation use the mapping.
        b.false_id, b.true_id = ids['0'], ids['1']
        random.seed(run['seed'])
        b.torch.manual_seed(run['seed'])
        b.torch.cuda.manual_seed_all(run['seed'])
        b.reset_adapter(run['seed'])
        return {'fresh_optimizer': True, 'fresh_adapter': True, 'seed': run['seed'],
                'fingerprint': b.fingerprint(), 'answer_token_ids': ids, 'encoding': mapping}

    def check_boundaries(self, package):
        b = self.backend
        texts = {r['prompt'] for batch in package['run']['batches'] for r in batch}
        texts.update(r['prompt'] for r in package['evaluation_requests'])
        for prompt in texts:
            rendered = b._render(prompt, 'R0')
            ids = b.tokenizer(rendered, add_special_tokens=False)['input_ids']
            for label in self.encoding.values():
                joined = b.tokenizer(rendered+label, add_special_tokens=False)['input_ids']
                if joined != ids+[b.word_id(label)]:
                    raise ValueError('answer token boundary differs')

    def train_batch(self, rows, *, step):
        b = self.backend
        samples = [(b.encode(r['prompt'], 'R0'), b.word_id(r['answer_text'])) for r in rows]
        rate = 1e-4*min(1., step/20)
        return {**b.train_batch(samples, rate), 'optimizer_updates': 1, 'actual_parameter_update': True}

    def score(self, row):
        b = self.backend
        ids = b.encode(row['prompt'], 'R0')
        b.model.eval()
        with b.torch.no_grad():
            logits = b._answer_logits([ids])[0].float()
            logp = logits.log_softmax(-1)
        lf, lt = float(logp[b.false_id]), float(logp[b.true_id])
        top = int(logits.argmax())
        return {'prediction': int(lt >= lf), 'logp_semantic_false': lf, 'logp_semantic_true': lt,
                'answer_mass': math.exp(lf)+math.exp(lt), 'input_tokens': len(ids),
                'top_token_id': top, 'top_token_text': b.tokenizer.decode([top], skip_special_tokens=False),
                'semantic_false_token_id': b.false_id, 'semantic_true_token_id': b.true_id}

    def save(self, path):
        return self.backend.save_adapter(path)

    def base_unchanged(self):
        return self.backend.frozen_unchanged()
