"""Independent, deterministic group-truth targets for the conditional Step4.

No model calls. Accepts only the already frozen synthetic task grammar.
Gold intermediate values are training targets / evaluation references, never
supplied as evaluation inputs. Preparing these targets does not trigger Step4.
"""
from functools import lru_cache
import re


NAME = r'[A-Za-z0-9_]+'


def group_truths(row):
    rule = row['rule']
    assert rule in ('0000', '0100', '1000', '1100')
    condition = row['condition']
    assert condition in ('B0', 'N0', 'N1', 'FNEW')
    effective = (str(1-int(rule[0]))+rule[1:]) if condition in ('N1', 'FNEW') else rule
    inner = any if effective[0] == '1' else all
    outer = all if effective[1] == '1' else any
    text = row['prompt']
    if condition in ('N0', 'N1', 'FNEW'):
        required = 'A support group is valid when '+('any' if effective[0] == '1' else 'all')+' of its members are valid.'
        assert required in text, 'notice semantics differ from row condition'
    facts, revoked, results, query = {}, [], {}, None
    for line in text.splitlines():
        if line.startswith('Fact '):
            m = re.fullmatch(r'Fact ('+NAME+r'): active=(true|false), scope=('+NAME+r'), version=(\d+)\.', line)
            assert m and m[1] not in facts
            facts[m[1]] = (m[2] == 'true', m[3], int(m[4]))
        elif line.startswith('Revoke '):
            m = re.fullmatch(r'Revoke ('+NAME+r'): scope=('+NAME+r'), version=(\d+)\.', line)
            assert m
            revoked.append((m[1], m[2], int(m[3])))
        elif line.startswith('Result '):
            m = re.fullmatch(r'Result ('+NAME+r'): support groups (.+)\.', line)
            assert m and m[1] not in results
            groups = re.findall(r'\[([^\[\]]+)\]', m[2])
            assert groups and re.sub(r'\[[^\[\]]+\]', '', m[2]).replace('|', '').strip() == ''
            members = [tuple(part.split(', ')) for part in groups]
            assert all(all(re.fullmatch(NAME, node) for node in group) for group in members)
            results[m[1]] = members
        elif line.startswith('Query:'):
            m = re.fullmatch(r'Query: is result ('+NAME+r') valid\?', line)
            assert m and query is None
            query = m[1]
    assert facts and results and query in results and not (set(facts) & set(results))
    active = {name: value and (name, scope, version) not in revoked
              for name, (value, scope, version) in facts.items()}
    visiting = set()

    @lru_cache(None)
    def value(node):
        if node in active:
            return active[node]
        assert node in results and node not in visiting, 'unknown/cyclic dependency'
        visiting.add(node)
        groups = tuple(inner(tuple(value(child) for child in group)) for group in results[node])
        visiting.remove(node)
        return outer(groups)

    group_values = tuple(inner(tuple(value(child) for child in group)) for group in results[query])
    final = outer(group_values)
    assert int(final) == row['target'] == row['boolean_target'], 'independent oracle disagrees with frozen target'
    return {'query_id': query, 'effective_rule': effective, 'group_truths': list(map(int, group_values)),
            'final_truth': int(final), 'group_count': len(group_values)}


def target_text(row, mapping):
    values = group_truths(row)
    body = ', '.join('G'+str(i+1)+':'+mapping[str(v)] for i,v in enumerate(values['group_truths']))
    return body+' -> '+mapping[str(values['final_truth'])]
