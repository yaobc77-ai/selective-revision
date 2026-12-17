"""Assigned-device engineering; it never changes the registered science recipe.

The three diagnostic updates are discarded by resetting the adapter and optimizer.
Every real run still starts from its registered seed and takes exactly600 updates.
"""
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from .engine import write

TOLERANCE = 1e-5
PROFILES = {
    'qwen27b': {'models':('A100','H200'),'minimum_MiB':80000,'native_memory':'80G',
               'union':'A100|H200','queues':('a100@','h200@')},
    'family7b': {'models':('A40','L40S','A100','H200'),'minimum_MiB':40000,'native_memory':'40G',
                'union':'A40|L40S|A100|H200','queues':('a40@','l40s@','a100@','h200@')},
}


def validate_device(name, major, memory_bytes, profile='qwen27b'):
    spec = PROFILES[profile]
    if (not any(model in name for model in spec['models'])
            or major not in (8, 9) or memory_bytes < spec['minimum_MiB']*1024**2):
        raise PermissionError('assigned device is outside the registered memory and CC8/9 model pool')


def device_record(torch, profile='qwen27b'):
    if torch.cuda.device_count() != 1:
        raise PermissionError('one scheduler-visible GPU required')
    props = torch.cuda.get_device_properties(0)
    validate_device(props.name, props.major, props.total_memory,profile)
    uuid = str(props.uuid)
    if not uuid.startswith('GPU-'):
        uuid = 'GPU-'+uuid
    native = subprocess.run(['nvidia-smi', '-i', uuid,
        '--query-gpu=uuid,name,memory.total,driver_version', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=20, check=True)
    cells = [x.strip() for x in native.stdout.strip().split(',')]
    if len(cells) != 4 or cells[0].lower() != uuid.lower() or not any(x in cells[1] for x in PROFILES[profile]['models']):
        raise PermissionError('CUDA and native device identity differ')
    return {'uuid': uuid, 'name': props.name, 'memory_bytes': props.total_memory,
            'compute_capability': [props.major, props.minor], 'native_driver_record': cells,
            'job_id': os.environ['JOB_ID'],'resource_profile':profile}


def training_forecast(step_seconds, score_seconds, train_steps, eval_rows, remaining):
    values = list(step_seconds)+list(score_seconds)+[remaining]
    if len(step_seconds) < 2 or not score_seconds or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('finite positive empirical throughput required')
    # Worst-length diagnostic batches; exclude only their first compilation step.
    steady_scores = score_seconds[1:] if len(score_seconds) > 1 else score_seconds
    estimate = 1.25*(statistics.mean(step_seconds[1:])*train_steps
                     +statistics.mean(steady_scores)*eval_rows)+180
    return {'passed': estimate <= remaining, 'estimated_remaining_seconds': estimate,
            'available_seconds': remaining, 'step_seconds': step_seconds,
            'score_seconds': score_seconds, 'training_steps': train_steps,
            'evaluation_rows': eval_rows, 'answer_content_used': False,
            'estimator': '1.25*(mean postcompile step*600 + mean postcompile score*registered rows)+180'}


def parity(wrapper, rows):
    b, t = wrapper.backend, wrapper.backend.torch
    checks, timings = [], []
    b.model.eval()
    for row in rows:
        ids = b.encode(row['prompt'], 'R0')
        tensors, mask = b._padded([ids])
        t.cuda.synchronize()
        before = time.monotonic()
        with t.no_grad(), b._context():
            manual = b._answer_logits([ids])[0].float()
        t.cuda.synchronize()
        timings.append(time.monotonic()-before)
        with t.no_grad(), b._context():
            standard = b.model(input_ids=tensors, attention_mask=mask, use_cache=False,
                               return_dict=True, logits_to_keep=1).logits[0,-1].float()
        delta = float((manual-standard).abs().max())
        passed = (math.isfinite(delta) and delta <= TOLERANCE
                  and int(manual.argmax()) == int(standard.argmax())
                  and bool(manual[b.true_id] >= manual[b.false_id]) == bool(standard[b.true_id] >= standard[b.false_id]))
        checks.append({'id': row.get('id'), 'tokens': len(ids), 'max_abs_logit_difference': delta,
                       'tolerance': TOLERANCE, 'passed': passed})
    return checks, timings


def training_gate(package, wrapper, output, deadline):
    output = Path(output)/'engineering'
    output.mkdir(exist_ok=False)
    b, t, run = wrapper.backend, wrapper.backend.torch, package['run']
    initial = wrapper.start_run(run)
    wrapper.check_boundaries(package)
    snapshot = wrapper.save(output/'initial_diagnostic.pt')
    # Only token lengths determine the representative batch set, never scores.
    lengths = {}
    def tokens(row):
        key = row['prompt']
        if key not in lengths:
            lengths[key] = len(b.encode(key, 'R0'))
        return lengths[key]
    chosen = sorted(enumerate(run['batches']), key=lambda item: (-max(map(tokens,item[1])), item[0]))[:3]
    rows = sorted(package['evaluation_requests'], key=lambda row: (-tokens(row), row['id']))[:4]
    t.cuda.reset_peak_memory_stats()
    checks, score_times = parity(wrapper, rows)
    write(output/'forward_parity.json', {'checks': checks, 'fixture': wrapper.fixture})
    if not all(check['passed'] for check in checks):
        raise ValueError('standard/manual forward parity failed on assigned GPU')
    zero_checks = wrapper.verify_zero_adapter(rows) if hasattr(wrapper,'verify_zero_adapter') else []
    if zero_checks and not all(check['passed'] for check in zero_checks):
        raise ValueError('zero LoRA differs from disabled adapter at registered initialization')
    steps = []
    for n, (batch_index, batch) in enumerate(chosen, 1):
        if time.monotonic()+180 >= deadline:
            raise TimeoutError('engineering has no remaining allocation margin')
        t.cuda.synchronize()
        start = time.monotonic()
        result = wrapper.train_batch(batch, step=n)
        t.cuda.synchronize()
        steps.append({'batch_index': batch_index, 'seconds': time.monotonic()-start, **result})
        write(output/'diagnostic_steps.json', {'steps': steps, 'science_updates': 0,
              'diagnostic_updates': n, 'discarded_before_registered_training': True})
        if result.get('optimizer_updates') != 1 or not math.isfinite(result['loss']):
            raise ValueError('finite actual forward/backward/update required')
    if b.fingerprint() == snapshot['fingerprint'] or not wrapper.base_unchanged():
        raise ValueError('diagnostic parameter update/frozen backbone check failed')
    b.load_adapter(output/'initial_diagnostic.pt', fingerprint=snapshot['fingerprint'], sha256=snapshot['sha256'])
    restored_checks, _ = parity(wrapper, rows)
    reset = wrapper.start_run(run)
    if (reset['fingerprint'] != initial['fingerprint'] or b.fingerprint() != snapshot['fingerprint']
            or b.optimizer.state or not all(row['passed'] for row in restored_checks)):
        raise ValueError('save/restore/reset did not reproduce the registered initialization')
    total = t.cuda.get_device_properties(0).total_memory
    peak = t.cuda.max_memory_allocated()
    scores = len(package['evaluation_requests'])*(2 if package.get('pre_training_reference') else 1)
    forecast = training_forecast([x['seconds'] for x in steps], score_times,
                                len(run['batches']), scores, deadline-time.monotonic())
    receipt = {'status': 'passed' if forecast['passed'] and peak <= .95*total else 'failed',
        'fixture': wrapper.fixture, 'run_id': run['run_id'], 'initial_fingerprint': snapshot['fingerprint'],
        'reset_fingerprint': reset['fingerprint'], 'forward_checks': checks,'zero_adapter_checks':zero_checks,
        'restore_checks': restored_checks, 'fresh_optimizer_after_reset': not bool(b.optimizer.state),
        'diagnostic_updates': 3, 'science_updates': 0, 'peak_allocated_bytes': peak,
        'peak_reserved_bytes': t.cuda.max_memory_reserved(), 'total_device_bytes': total,
        'forecast': forecast, 'frozen_backbone_unchanged': wrapper.base_unchanged()}
    write(output/'admission.json', receipt)
    if receipt['status'] != 'passed':
        raise RuntimeError('assigned GPU memory/time admission failed; no science updates started')
    return receipt
