"""Small deterministic I/O and prompt helpers for the composition experiment."""
import hashlib
import json
import os
from pathlib import Path

RULES = ['0000', '0100', '1000', '1100']
SEEDS = [11, 23, 37]
CONDITIONS = ['B0', 'C', 'L', 'E0', 'E1']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def clauses(rule):
    return ["A support group is valid when " + ('any' if rule[0]=='1' else 'all') + " of its members are valid.",
            "A result is valid when " + ('all' if rule[1]=='1' else 'any') + " of its support groups are valid."]


def prompt(state, query, rule=None, condition='B0'):
    if condition != 'B0' and rule not in RULES:
        raise ValueError('rule required for a notice')
    if condition not in CONDITIONS + ['FNEW']:
        raise ValueError('unknown condition')
    text = ["Decide whether the queried result is valid using your learned validity procedure.",
            "An active fact is valid unless revoked by a matching event; an inactive fact is invalid. A revocation matches when both scope and version equal the named fact's values. Support groups list their members.",
            "If an update is supplied, it takes priority over earlier rules. Keep every unmentioned part of the procedure unchanged."]
    if condition in ['E0','E1']:
        text += ['Original procedure: '+ ' '.join(clauses(rule))]
    if condition in ['C','E0']:
        text += ['Confirmation: keep this clause unchanged. '+clauses(rule)[0]]
    if condition in ['L','E1']:
        changed = str(1-int(rule[0]))+rule[1:]
        text += ['Update: replace the support-group clause with this clause. '+clauses(changed)[0]]
    if condition == 'FNEW':
        changed = str(1-int(rule[0]))+rule[1:]
        text += ['For this decision, use this complete procedure: '+ ' '.join(clauses(changed))]
    text += ['State:']
    text += [f"Fact {x['id']}: active={str(bool(x['active'])).lower()}, scope={x['scope']}, version={x['version']}." for x in state['facts']]
    text += [f"Revoke {x['target']}: scope={x['scope']}, version={x['version']}." for x in state['events']]
    for item in state['results']:
        groups = ' | '.join('['+', '.join(g)+']' for g in item['groups'])
        text.append(f"Result {item['id']}: support groups {groups}.")
    text += [f"Query: is result {query} valid?", "Your final answer must be exactly false or true.", 'Answer:']
    return '\n'.join(text)


def target_rule(rule, condition):
    return str(1-int(rule[0]))+rule[1:] if condition in ['L','E1','FNEW'] else rule


def run_id(rule, seed):
    return f'rule{rule}_seed{seed}'
