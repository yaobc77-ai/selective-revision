"""Recheck R12 descriptive counts. No inference, training or model access.

Default: compare saved CSVs beside this file with records in ../evidence.
--root selects a package containing evidence/. --write explicitly rebuilds the
two summary CSVs beside this script. Run with Python 3.10+ and assertions on.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RULES = ('0100', '1000')  # ALL/ALL and ANY/ANY
ARMS = ('noB', 'B')
ROLES = ('affected', 'residual', 'stable_true', 'stable_false')
TASKS = list(product(('B0', 'N0', 'N1', 'FNEW'), ROLES))
LOCAL = TASKS[8:12]  # change, boundary and two ordinary stays
SEEDS = {42: 227, 43: 231, 44: 230}


def check_training(a, b, seed, polarity):
    assert len(a) == len(b) == 2400
    assert len({(x['step'], x['slot']) for x in a}) == 2400
    assert Counter(x['condition'] for x in a) == {'N1': 1200, 'B0': 600, 'N0': 600}
    assert Counter(x['condition'] for x in a if x['role'] == 'residual') == {'B0': 150, 'N0': 150}
    changed = []
    keys = ('step', 'slot', 'condition', 'family_id', 'target')
    for x, y in zip(a, b):
        if x == y:
            continue
        assert all(x[k] == y[k] for k in keys)
        assert x['condition'] == 'N1' and x['query_id'] != y['query_id']
        assert x['role'] in ROLES[2:] and y['role'] == 'residual'
        changed.append(x['family_id'])
    assert len(changed) == len(set(changed)) == 512
    for data in (a, b):
        local = [x for x in data if x['condition'] == 'N1']
        assert all(x['target'] == polarity[x['role']] for x in local)
        assert sum(x['role'] == 'affected' for x in local) == SEEDS[seed]
    # The only edits were ordinary stays -> boundaries, so affected rows are identical.
    return len(changed)


def main_study(folder):
    out = []
    failures = {}
    graphs = None
    with ZipFile(folder / 'main_study.zip') as z:
        for rule, fmt, seed in product(RULES, ('direct', 'cot'), SEEDS):
            pair = f'{rule}_{fmt}_{seed}'
            names = [f'symbolic_{rule}_{fmt}_{arm}_seed{seed}.jsonl' for arm in ARMS]
            polarity = dict(zip(ROLES, (1, 0, 1, 0) if rule == '0100' else (0, 1, 1, 0)))
            a, b = [list(map(json.loads, z.open('train/' + name))) for name in names]
            swaps = check_training(a, b, seed, polarity)
            record = dict(pair=pair, local_rows_per_arm=1200, identical_change_rows=SEEDS[seed],
                          ordinary_to_boundary=swaps, change_gold=polarity['affected'],
                          boundary_gold=polarity['residual'])
            correct = {arm: defaultdict(dict) for arm in ARMS}
            evaluation = [[q for q in map(json.loads, z.open('eval/' + name)) if q['panel'] == 'main']
                          for name in names]
            for x, y in zip(*evaluation, strict=True):
                key = (x['condition'], x['role'])
                graph = x['family_id']
                assert key in TASKS and key not in correct['B'][graph]
                assert all(x[k] == y[k] for k in ('condition', 'role', 'family_id', 'query_id',
                                                  'prompt_sha256', 'target'))
                if key in LOCAL:
                    assert x['target'] == polarity[x['role']]
                for arm, row in zip(ARMS, (x, y)):
                    answer = row['parsed']
                    assert answer['status'] in ('complete', 'format_error')
                    valid = answer['status'] == 'complete'
                    correct[arm][graph][key] = valid and answer['prediction'] == row['target']
                    if key in LOCAL:
                        field = f"{arm}_true_{key[1]}"
                        record[field] = record.get(field, 0) + int(valid and answer['prediction'] == 1)
                        field = f"{arm}_local_invalid"
                        record[field] = record.get(field, 0) + int(not valid)
            for arm, scores in correct.items():
                if graphs is None:
                    graphs = set(scores)
                assert len(scores) == 64 and scores.keys() == graphs
                cells = {k: sum(g[k] for g in scores.values()) for k in TASKS}
                failed = [k for k in TASKS if cells[k] < 61]
                local_pass = int(min(cells[k] for k in LOCAL[:2]) >= 61)
                if arm == 'B' and local_pass and failed:
                    assert failed == [('FNEW', 'affected')]
                    failures[pair] = cells[failed[0]]
                record[arm + '_local_pass'] = local_pass
                record[arm + '_all_pass'] = int(not failed)
                record[arm + '_full_change_correct'] = cells['FNEW', 'affected']
                record[arm + '_local_joint'] = sum(g[LOCAL[0]] and g[LOCAL[1]] for g in scores.values())
                record[arm + '_all_joint'] = sum(all(g.values()) for g in scores.values())
            transitions = Counter()
            for graph in graphs:
                n, b = (correct[arm][graph] for arm in ARMS)
                if n[LOCAL[0]] and not n[LOCAL[1]] and b[LOCAL[1]]:
                    transitions[b[LOCAL[0]]] += 1
            record['boundary_gain_change_kept'] = transitions[True]
            record['boundary_gain_change_lost'] = transitions[False]
            out.append(record)
    assert failures == {'0100_direct_44': 58, '0100_cot_44': 57, '1000_direct_42': 37}
    for key, expected in [('local_pass', (0, 7)), ('all_pass', (0, 4)),
                          ('local_joint', (63, 619)), ('all_joint', (51, 552))]:
        assert tuple(sum(r[f'{arm}_{key}'] for r in out) for arm in ARMS) == expected
    assert sum(r['boundary_gain_change_kept'] for r in out) == 562
    assert sum(r['boundary_gain_change_lost'] for r in out) == 48
    example = next(r for r in out if r['pair'] == '1000_direct_43')
    for arm, expected in zip(ARMS, [(1, 10, 64, 0, 0, 10, 7), (36, 58, 64, 0, 0, 26, 4)]):
        fields = ['true_' + role for role in ROLES] + ['local_invalid', 'local_joint', 'all_joint']
        assert tuple(example[arm + '_' + k] for k in fields) == expected
    return out


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def two_notices(folder):
    # These are archived endpoint summaries, not individual generations.
    endpoints = read_csv(folder / 'two_notice_endpoints.csv')
    blocks = read_csv(folder / 'two_notice_blocks.csv')
    assert len(endpoints) == 32 and len(blocks) == 8
    assert {r['block'] for r in blocks} == {f'{i:02d}' for i in range(1, 9)}
    lookup = {r['endpoint']: r for r in endpoints}
    out = []
    for block in blocks:
        for rule, arm in product(RULES, 'UD'):
            row = lookup[f"{block['block']}/{rule}/{arm}"]
            def count(field, total):
                n, d = map(int, row[field].split('/'))
                assert d == total and 0 <= n <= d
                return n
            p, q = (count('full_XY_' + k, 64) for k in 'PQ')
            joint = count('local_XY_joint', 32)
            assert joint == int(block[arm + '_' + rule])
            out.append(dict(block=block['block'], rule=rule, arm=arm, full_P_correct=p,
                            full_Q_correct=q, full_correct=p+q, full_items=128,
                            full_joint=count('full_XY_joint', 32), local_joint=joint, graphs=32))
    for arm, expected in [('U', (505, 513, 1018, 2048, 1, 3, 512)),
                          ('D', (467, 551, 1018, 2048, 9, 7, 512))]:
        assert tuple(sum(r[k] for r in out if r['arm'] == arm)
                     for k in list(out[0])[3:]) == expected
    wins = sum(all(int(r['D_' + h]) > int(r['U_' + h]) for h in RULES) for r in blocks)
    assert wins == 0
    return out


def main():
    if not __debug__:
        raise RuntimeError('Run without -O. Assertions are required.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    for name, verify in [('r12_pairs.csv', main_study), ('r12_v2.csv', two_notices)]:
        rows = verify(args.root / 'evidence')
        path = HERE / name
        if args.write:
            with path.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
        assert read_csv(path) == [{k: str(v) for k, v in r.items()} for r in rows], name
        print(f'PASS {name} ({len(rows)} rows)')
    print('Local thresholds 0/12 vs 7/12. All thresholds 0/12 vs 4/12.')
    print('Local joint 63 vs 619 of 768. Boundary gains with change kept/lost 562/48.')
    print('U and D full XY 1018/2048 each. Joint full 1 vs 9, local 3 vs 7 of 512.')
    print('D strict wins on both rules 0/8.')


if __name__ == '__main__':
    main()
