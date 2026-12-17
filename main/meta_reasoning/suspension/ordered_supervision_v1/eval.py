"""Complete registered unrestricted-generation opportunities, with raw outputs."""
import json
from pathlib import Path
import time

from ..robustness_expansion_v1.engine import append, write
from .contract import require, summarize


def evaluate(package, wrapper, output, endpoint, deadline, state):
    output = Path(output)
    queries = package['evaluation_requests']; run = package['run']
    records = []
    require(endpoint['completed_steps'] == 600 and endpoint['fingerprint'] == wrapper.backend.fingerprint(), 'final trained endpoint required')
    protected = {'id', 'request_id', 'run_id', 'prompt_sha256', 'target', 'reference_group_truths', 'prompt'}
    for offset in range(0, len(queries), 4):
        require(time.monotonic()+120 < deadline, 'finite evaluation margin reached')
        batch = queries[offset:offset+4]
        values = wrapper.generate([q['prompt'] for q in batch], run['recipe'])
        require(len(values) == len(batch), 'generation opportunity count changed')
        for query, value in zip(batch, values):
            require(not (protected & set(value)), 'backend overwrote authoritative identity or gold')
            record = {'id': query['id'], 'run_id': run['run_id'], 'prompt_sha256': query['prompt_sha256'],
                      'adapter_fingerprint': endpoint['fingerprint'], 'checkpoint_sha256': endpoint['sha256'],
                      'status': 'complete', **value}
            append(output/'eval.jsonl', record)
            records.append(record)
        state['completed_evaluations'] = len(records)
        if len(records) % 32 == 0 or len(records) == len(queries):
            write(output/'run_status.json', state)
    require(wrapper.backend.fingerprint() == endpoint['fingerprint'] and wrapper.base_unchanged(), 'evaluation changed weights')
    metrics = summarize(queries, records, run['recipe'])
    metrics.update(fixture=False, run_id=run['run_id'], rule=run['rule'], seed=run['seed'], recipe=run['recipe'],
                   block=package['block'], model_key=package['model_key'], completed_training_steps=600,
                   final_checkpoint=endpoint, registered_fixed_decoding_batch_size=4,
                   claimed_internal_causal_mechanism=False)
    write(output/'metrics.json', metrics)
    return metrics
