"""Recalculate Section 6's local-notice outcomes from compact data or an independent run."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from meta_reasoning.suspension.revision_notice_only_v1 import no_main_analysis as a
from meta_reasoning.suspension.revision_notice_only_v1 import no_main_readings as r
from meta_reasoning.suspension.revision_notice_only_v1 import portable
from meta_reasoning.suspension.revision_notice_only_v1.no_common import own_quantifier

HERE = Path(__file__).resolve().parent
RULES = {'1100':'ANY/ALL', '0100':'ALL/ALL', '1000':'ANY/ANY', '0000':'ALL/ANY'}

def archived():
    with (HERE/'results/generations.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    for item in rows:
        code = item['run_id'][4:8] if item['run_id'] != 'base' else None
        item['rule'] = code
        item['request_id'] = ':'.join([item['condition'], code or item['group'],
                                       item['family_id'], item['query_id']])
        for field in ('prediction','target','output_tokens','seed'):
            item[field] = int(item[field]) if item[field] else None
    with (HERE/'results/scores.csv').open(encoding='utf8') as f:
        scores = list(csv.DictReader(f))
    return rows, scores

def paired(plan, rows, scores):
    records, _, _ = a.inputs(plan, rows)
    eligible = {tag for tag,x in records.items() if r.stage1(plan,tag[4:8],x)['passed']}
    print('Eligible adapters:', sorted(eligible))
    answers = {}
    for x in rows:
        if x['stage'] in ('stage1','stage2') and x['status'] in a.GENERATED:
            k = (x['run_id'],x['request_id'])
            assert k not in answers
            answers[k] = x
    first = {}
    for x in scores:
        if x['state']=='terminal' and x['status']=='ok':
            k = (x['run_id'],x['request_id'])
            assert k not in first
            first[k] = int(float(x['logits_true']) >= float(x['logits_false']))
            assert first[k] == int(x['prediction'])
    A, B = defaultdict(Counter), defaultdict(Counter)
    for pair in plan['joint_pairs']['all']:
        for side in ('key','partner'):
            tag = pair[side+'_tag']
            if tag not in eligible:
                continue
            for u in pair['units']:
                row = answers[tag,u[side+'_real']]
                A[RULES[tag[4:8]],pair['seed']].update(
                    attempted=1,valid=int(row['status']=='ok'),
                    correct=int(row['status']=='ok' and row['prediction']==row['target']))
    for (name, seed), cell in sorted(A.items()):
        print('8A', name, seed, dict(cell))
    for tag in sorted(eligible):
        code = tag[4:8]
        own = own_quantifier(code)
        new = 'any' if own=='all' else 'all'
        for q in plan['items'][code]:
            key = q['family_id']+':'+q['query_id']
            old, update = [answers[tag, mode+':'+code+':'+key] for mode in ('noop','real')]
            f, g = [first[tag, 'score:state_'+k+':'+key] for k in (own,new)]
            if old['status']!='ok' or old['prediction']!=old['target'] or f!=old['target']:
                continue
            if old['target']!=update['target']:
                kind = 'change'
            elif code in ('0100','1000') and q['other_b_real']!=q['target_real']:
                kind = 'boundary'
            else:
                kind = 'ordinary'
            B[RULES[code],kind].update(n=1,first_right=int(g==update['target']),
                think_right=int(update['status']=='ok' and update['prediction']==update['target']),
                unfinished=int(update['status']=='truncated'))
    for k, cell in sorted(B.items()):
        print('8B', *k, dict(cell))
    base = {(g,x['family_id'],x['query_id']) for g,items in plan['base_items'].items()
            for x in items if x['discriminating']}
    actual = [x for x in rows if x['stage']=='base' and x['status'] in a.GENERATED and
              (x['group'],x['family_id'],x['query_id']) in base]
    truncated = sum(x['status']=='truncated' for x in actual)
    print('Untuned local, truncated / discriminating:', truncated, len(actual))
    return eligible, A, B, (truncated,len(actual))

def verify_saved(plan, rows, scores):
    eligible,A,B,control = paired(plan,rows,scores)
    assert len(eligible)==9 and control==(28,31)
    assert [tuple(A[name,k][x] for x in ('attempted','valid','correct'))
        for name in ('ANY/ALL','ANY/ANY') for k in (11,37)] == [
            (20,19,15),(20,10,10),(20,20,18),(20,20,20)]
    assert sum(c['n'] for c in B.values())==301
    for name, expected in [('ANY/ALL',[44,1,28,11,0,0,0,0]),('ALL/ALL',[27,1,23,0,27,27,7,4]),
                           ('ANY/ANY',[16,0,3,0,44,44,42,0]),('ALL/ANY',[23,1,0,0,0,0,0,0])]:
        assert [B[name,k][field] for k in ('change','boundary')
            for field in ('n','first_right','think_right','unfinished')] == expected
    steps=json.loads((HERE/'results/steps.json').read_text(encoding='utf8'))
    assert Counter(t['stratum'] for t in steps)==dict(base=8,noop=8,real=8)
    totals=Counter()
    for t in steps:
        for node in t['intermediate_ids']:
            x, y = t['extractor'].get(node), t['reader'].get(node)
            totals.update(program=int(x is not None),reader=int(y is not None),agree=int(x is not None and x==y))
    assert totals==dict(agree=62,program=63,reader=84)
    print('24-text audit, intermediate claims:',dict(totals))
    print('PASS archived score reconstruction and prompt hashes')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,help='A completed local rerun, instead of the archived score tables.')
    opts=parser.parse_args()
    if not __debug__:
        raise SystemExit('Keep Python assertions enabled.')
    plan=portable.make_plan()
    if opts.run:
        if json.loads((opts.run/'receipt.json').read_text())['status']!='complete':
            raise SystemExit('A complete run is required for the full comparison.')
        rows, bad=a.load(opts.run/'generations.jsonl')
        scores, bad2=a.load(opts.run/'scores.jsonl')
        if bad or bad2:
            raise SystemExit('Malformed rows.')
        paired(plan, rows, scores)
    else:
        verify_saved(plan,*archived())
