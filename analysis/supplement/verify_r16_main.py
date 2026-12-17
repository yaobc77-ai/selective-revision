"""Verify R16 main-study denominators and the Section 3 breakdown from the archive."""
from collections import Counter, defaultdict
from itertools import product
import json
import csv
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
roles = ('affected', 'residual', 'stable_true', 'stable_false')
conditions = ('B0', 'N0', 'N1', 'FNEW')
updated = {'0100': '1100', '1000': '0000'}
other = {'0100': '1000', '1000': '0100'}
if not __debug__:
    raise SystemExit('Run with assertions enabled.')
with ZipFile(root / 'evidence' / 'main_study.zip') as archive:
    def read(key):
        with archive.open(key) as stream:
            yield from map(json.loads, stream)

    train = {g['id']: g['labels'] for g in read('graphs/training.jsonl')}
    graphs = [g['id'] for g in read('graphs/confirmation.jsonl')]
    assert len(train) == 512 and len(set(graphs)) == len(graphs) == 64
    templates = json.loads(archive.read('prompts.json'))
    files = [k for k in archive.namelist() if k.startswith('train/') and k.endswith('.jsonl')]
    assert len(files) == 36
    with Path(__file__).with_name("scope_72_to_36.csv").open(encoding="utf-8-sig",newline="") as f:
        scope=list(csv.DictReader(f))
    assert len(scope)==72 and len({q["run_id"] for q in scope})==72
    assert sum(int(q["complete_at_scope_review"]) for q in scope)==14
    assert all(q["completed_in_final_scope"]=="1" for q in scope if q["complete_at_scope_review"]=="1")
    assert {q["run_id"] for q in scope if q["completed_in_final_scope"]=="1"}=={Path(x).stem for x in files}
    assert Counter(q["branch"] for q in scope if q["deferred"]=="1")==Counter(cross_model=18,other_approval=12,label_balanced=6)
    counts = Counter()
    exceptions, changes = {}, defaultdict(dict)
    for file in files:
        name = Path(file).stem
        rule = name.split('_')[1]
        condition_roles = Counter()
        batch = defaultdict(Counter)
        for row in read(file):
            m = train[row['family_id']]
            q, c = row['query_id'], row['condition']
            old, new, both = (m[k][q] for k in (rule, updated[rule], other[rule]))
            role = ('affected' if old != new else 'residual' if new != both
                    else 'stable_true' if new else 'stable_false')
            assert (row['role'], row['old_target'], row['new_target']) == (role, old, new)
            assert row['target'] == (new if c == 'N1' else old)
            batch[row['step']][c] += 1
            condition_roles[c, role] += 1
        assert len(batch) == 600
        assert all(b == Counter(B0=1, N0=1, N1=2) for b in batch.values())
        assert all(condition_roles[key] == 150 for key in product(('B0', 'N0'), roles))
        assert condition_roles['N1', 'residual'] == (0 if '_noB_' in name else 512)
        approval = name.startswith('business')
        n = 20 if approval else 64
        scores, seen = Counter(), set()
        for row in read('eval/' + name + '.jsonl'):
            if row['panel'] != 'main':
                continue
            key = row['condition'], row['role']
            case = key + (row['family_id'],)
            assert case not in seen
            seen.add(case)
            if approval and key[0] == 'N1':
                assert 'evidence packet' in templates[row['prompt_sha256']].lower()
            answer = row['parsed']
            scores[key] += int(answer['status'] == 'complete' and answer['prediction'] == row['target'])
        assert seen == set(product(conditions, roles, graphs[:n]))
        failed = {k: v for k, v in scores.items() if v * 100 < 95 * n}
        if approval:
            counts['approval'] += 1
            counts['approval_passed'] += not failed
        elif 'ans_first' not in name:
            _, _, fmt, arm, seed = name.split('_')
            changes[rule, fmt, seed][arm] = scores['N1','affected']
            if arm == 'B':
                counts['passed'] += not failed
                if all(('N1',r) not in failed for r in roles[:2]):
                    counts['local'] += 1
                    if failed:
                        assert set(failed) == {('FNEW','affected')}
                        exceptions[name] = failed['FNEW','affected']
    assert counts == Counter(approval=6, approval_passed=4, passed=4, local=7)
    assert exceptions == {'symbolic_0100_direct_B_seed44':58,
                          'symbolic_0100_cot_B_seed44':57,
                          'symbolic_1000_direct_B_seed42':37}
    diff = [(s['B'] - s['noB']) * 100 / 64 for s in changes.values()]
    assert len(diff) == 12 and (round(mean(diff), 1), round(median(diff), 1)) == (-6.9, -1.6)
    print('PASS 86,400 presentations, four balanced roles per old-rule prompt, approval 4/6 on first 20 graphs')
    print('PASS local vs. all conditions, three full-rule change shortfalls, mean and median paired differences')
    print('95%% two-sided exact binomial interval for 0/8: [0, %.3f]' % (1 - .025 ** (1/8)))

