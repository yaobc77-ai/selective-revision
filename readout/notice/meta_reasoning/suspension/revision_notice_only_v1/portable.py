"""Portable data reconstruction and local adapter receipt checks."""
import datetime
import hashlib
import json
from pathlib import Path
from .no_common import HERE, notice_prompt, plain_prompt, v3

STEP_EXTRACT = HERE / 'step_extract.py'

class StopBudget(RuntimeError):
    pass

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def lf_sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()

def make_plan(packet=None):
    read = v3('common').read
    plan = read(HERE / 'design.json')
    families = read(HERE.parent / 'rule_revision_composition_v3/materials.json')['families']
    states = {x['id']: x['state'] for x in families}
    for request in plan['requests'] + plan['score_requests']:
        state, query = states[request['family_id']], request['query_id']
        if request['condition'] == 'B0':
            text = plain_prompt(state, query)
        else:
            clause = request.get('stated', request['condition'].removeprefix('state_'))
            text = notice_prompt(state, query, clause)
        if hashlib.sha256(text.encode()).hexdigest() != request['prompt_hash']:
            raise ValueError('prompt digest mismatch: ' + request['id'])
        request['prompt'] = text
    if packet is not None:
        folder = packet.parent / 'old_rule_training/runs'
        supplied = read(folder / 'receipt.json')['adapters']
        if set(supplied) != set(plan['v3_adapters']):
            raise ValueError('Expected all 12 adapter names')
        for tag, info in supplied.items():
            archive = plan['v3_adapters'][tag]
            if info['file'] != tag + '.pt' or info['initial_fingerprint'] != archive['initial_fingerprint']:
                raise ValueError('Unexpected adapter identity: ' + tag)
            if archive['fingerprint'] != info['fingerprint']:
                print('New weights differ from archived weights:', tag)
        plan['v3_adapters'] = supplied
        plan['source']['v3_adapter_dir'] = str(folder / 'adapters')
    return plan
