"""Report the 36 endpoints from eval logs or the archived main_study.zip."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from contextlib import nullcontext

from reproduce import DESIGN, generate, build
from meta_reasoning.suspension.ordered_supervision_v1.contract import require, summarize


def get_scores(run_id, evaluation, predictions):
    recipe = '_'.join(run_id.split('_')[2:-1])
    require(len(predictions) == len(evaluation), 'missing evaluation opportunities')
    summary = summarize(evaluation, predictions, recipe)
    cells = {k: v for k, v in summary['subgroups'].items() if k.startswith('main/')}
    n = 20 if run_id.startswith('business_') else 64
    require(len(cells) == 16 and all(c['registered'] == n for c in cells.values()), 'unexpected panel')
    low = min(c['correct'] for c in cells.values())
    change, boundary = [cells['main/N1/'+r]['correct'] for r in ('affected', 'residual')]
    return run_id, n, change, boundary, low, int(low * 100 >= n * 95)


def archived(z, run_id):
    qs, outputs = [], []
    with z.open('eval/'+run_id+'.jsonl') as inp:
        for r in map(json.loads, inp):
            r.update(run_id=run_id, evaluation_panel=r['panel'], group_count=len(r['reference_group_truths']))
            qs.append(r)
            outputs.append(dict(id=r['id'], run_id=run_id, prompt_sha256=r['prompt_sha256'],
                                parsed=r['parsed'], raw_response=r['response']))
    return qs, outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--archive', type=Path, help='published main_study.zip')
    src.add_argument('--runs', type=Path, help='parent of run_id/eval.jsonl directories')
    args = ap.parse_args()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['adapter', 'trials_per_condition', 'local_change_correct',
                  'local_boundary_correct', 'worst_correct', 'all_16_pass'])
    if args.runs:
        graphs = generate()
    with (ZipFile(args.archive) if args.archive else nullcontext()) as z:
        for run_id in DESIGN['runs']:
            if z is not None:
                q, records = archived(z, run_id)
            else:
                q = build(run_id, *graphs)['evaluation_requests']
                with (args.runs/run_id/'eval.jsonl').open(encoding='utf8') as inp:
                    records = list(map(json.loads, inp))
            out.writerow(get_scores(run_id, q, records))


if __name__ == '__main__':
    main()
