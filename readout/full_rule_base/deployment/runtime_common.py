"""Immutable packet and tokenizer checks, shared by CPU preflight and GPU entry."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_runtime(protocol):
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'PYTHONNOUSERSITE'):
        if os.environ.get(key) != '1':
            raise ValueError('offline isolated environment required: '+key)
    versions = {name: importlib.metadata.version(name) for name in protocol['runtime_versions']}
    if versions != protocol['runtime_versions']:
        raise ValueError('runtime versions differ from previously validated environment')
    return versions


def validate_cases(cases):
    if len(cases) != 256 or len({r['id'] for r in cases}) != 256:
        raise ValueError('exact 256 unique cases required')
    expected = {(f'test-new-{i:03d}', rule, role) for i in range(16)
                for rule in ('0000', '0100', '1000', '1100')
                for role in ('affected', 'residual', 'stable_false', 'stable_true')}
    if {(r['family_id'], r['rule'], r['role']) for r in cases} != expected:
        raise ValueError('full family/rule/role coverage differs')
    for r in cases:
        if (r['condition'] != 'FNEW' or type(r['target']) is not int or r['target'] not in (0, 1)
                or canonical(r['prompt']) != r['prompt_sha256']
                or type(r['generation_seed']) is not int or not 0 <= r['generation_seed'] < 2**32):
            raise ValueError('invalid case binding')
    return cases


def tokenize_all(root, tokenizer, protocol):
    cases = validate_cases(read(root/'materials/requests.json'))
    summaries = [json.loads(line) for line in (root/'materials/rendered_summaries.jsonl').read_text(encoding='utf8').splitlines()]
    expected = {r['id']: r for r in summaries}
    if len(expected) != 256 or set(expected) != {r['id'] for r in cases}:
        raise ValueError('tokenizer receipt coverage differs')
    if canonical(tokenizer.chat_template) != protocol['model_config']['model']['chat_template_hash']:
        raise ValueError('template hash differs')
    for word, token in (('false', 3721), ('true', 1802)):
        if tokenizer(word, add_special_tokens=False)['input_ids'] != [token]:
            raise ValueError('answer token mapping differs')
    cache = {}
    for row in cases:
        for mode in ('R0', 'R2'):
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=mode == 'R2', preserve_thinking=False)
            ids = list(tokenizer(rendered, add_special_tokens=False)['input_ids'])
            exp = expected[row['id']]['modes'][mode]
            if (hashlib.sha256(rendered.encode()).hexdigest() != exp['rendered_utf8_sha256']
                    or canonical(ids) != exp['token_ids_sha256'] or len(ids) != exp['input_tokens']
                    or len(ids)+protocol['decoding']['max_new_tokens'] > protocol['model_config']['menu']['max_sequence_tokens']):
                raise ValueError('render/token parity failed: '+row['id']+':'+mode)
            cache[row['id'], mode] = {'ids': ids, **exp}
    return cases, cache


def load_tokenizer(protocol):
    from transformers import AutoTokenizer
    cfg = protocol['model_config']['model']
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'], revision=cfg['tokenizer_revision'],
        local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer required')
    return tokenizer
