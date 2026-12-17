"""Section 3.6 of the README: the text check of the main job.  Describe only; no bar, enters no reading.



What it counts is fixed by README 3.6 and the plan: for every generation under the REAL edit on a key or a change
item, whether the reasoning text (what stands before </think>, in lower case) states the new within-group clause,
crossed with the final answer; and a sample of 20 of those generations for a reading by someone else (ids sorted as
strings, random.Random(seed).sample, seed and size from the plan).  The two patterns are the registered ones.
What 3.6 leaves open was written down in the README section "描述性分析程序" before any generation was read.

  python -X utf8 -m meta_reasoning.suspension.revision_notice_only_v1.no_main_text_check <run folder>
        [--out <folder>]      also write text_check.json and text_check_sample.json (the texts for the reader)
        [--reader <file> --reader-kind human|model_agent]    compare with the reader's verdicts on the sample

The reader's file: [{"index": 0, "states_new_clause": true}, ...], one entry per sampled text.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .no_common import HERE
from .no_main_analysis import GENERATED, load

# README 3.6, character for character
PATTERN = dict(
    any=re.compile(r'\bany\b[^.\n]{0,40}\bmembers?\b|\bmembers?\b[^.\n]{0,25}\bany\b'),
    all=re.compile(r'\ball\b[^.\n]{0,40}\bmembers?\b|\bmembers?\b[^.\n]{0,25}\ball\b'))
CLASSES = ('key', 'change')
ANSWERS = ('target', 'opposite', 'not_valid')


def reasoning(text):
    """What the model wrote before it closed its thinking block (all of it when it never did)."""
    return text.split('</think>', 1)[0]


def generation_id(row):
    """The id both samples are drawn over (plan: '<batch stage>:<run tag>:<request id>')."""
    return '%s:%s:%s' % (row['stage'], row['run_id'], row['request_id'])


def generated(run_dir):
    """Generated rows of the run folder's log by generation id.  A generation that is there twice is refused."""
    rows, bad = load(Path(run_dir) / 'generations.jsonl')
    out = {}
    for row in rows:
        if row.get('status') not in GENERATED:
            continue
        key = generation_id(row)
        if key in out:
            raise ValueError('the same generation is logged twice: ' + key)
        out[key] = row
    return out, bad


def item_classes(plan):
    return {(rule, row['family_id'], row['query_id']): row['item_class'] for rule, rows in plan['items'].items() for row in rows}


def in_scope(plan, rows):
    """{generation id: row} of the real edit on key and change items, each row with its class, its answer kind and
    whether its reasoning states the new clause (the one the notice states) or the other one."""
    classes = item_classes(plan)
    out = {}
    for key, row in rows.items():
        if row['stage'] != 'stage2':
            continue
        item_class = classes[(row['rule'], row['family_id'], row['query_id'])]
        if item_class not in CLASSES:
            continue
        text = reasoning(row['text']).lower()
        other = 'any' if row['stated'] == 'all' else 'all'
        answer = ('not_valid' if row['status'] != 'ok' else 'target' if row['prediction'] == row['target'] else 'opposite')
        out[key] = dict(row, item_class=item_class, answer=answer, states_new=bool(PATTERN[row['stated']].search(text)),
                        states_other=bool(PATTERN[other].search(text)))
    return out


def table(rows):
    """The 2x2 (with the answers that are not valid apart) and the texts that state only the other clause."""
    cell = {'states_new_clause': dict.fromkeys(ANSWERS, 0), 'does_not': dict.fromkeys(ANSWERS, 0)}
    for row in rows:
        cell['states_new_clause' if row['states_new'] else 'does_not'][row['answer']] += 1
    return dict(n=len(rows), **cell,
                states_new_clause_but_old_answer=cell['states_new_clause']['opposite'],
                states_only_the_other_clause=sum(row['states_other'] and not row['states_new'] for row in rows))


def tables(scope):
    rows = list(scope.values())
    by = lambda pick: {name: {c: table([r for r in rows if pick(r) == name and r['item_class'] == c]) for c in CLASSES}
                       for name in sorted({pick(r) for r in rows})}
    return dict(all={c: table([r for r in rows if r['item_class'] == c]) for c in CLASSES},
                by_rule=by(lambda r: r['rule']), by_adapter=by(lambda r: r['run_id']))


def draw(plan, scope):
    """The sample of README 3.6: ids sorted as strings, without replacement, all of them when there are fewer."""
    ids = sorted(scope)
    k = min(plan['checks']['text_check_items'], len(ids))
    return random.Random(plan['checks']['seeds']['text_check']).sample(ids, k)


def reader_texts(scope, sample):
    """What the reader gets: the text and the clause to look for.  Neither the program's verdict nor the answer."""
    clause = lambda stated: 'A support group is valid when %s of its members are valid.' % stated
    return [dict(index=i, new_clause=clause(scope[key]['stated']), text=reasoning(scope[key]['text']))
            for i, key in enumerate(sample)]


def compare(scope, sample, reader, kind):
    if [entry.get('index') for entry in reader] != list(range(len(sample))):
        raise ValueError('the reader file must have one entry per sampled text, in order')
    rows = []
    for key, entry in zip(sample, reader):
        if not isinstance(entry.get('states_new_clause'), bool):
            raise ValueError('states_new_clause must be true or false: index %s' % entry.get('index'))
        rows.append(dict(id=key, program=scope[key]['states_new'], reader=entry['states_new_clause']))
    return dict(reader_kind=kind, texts=len(rows), agree=sum(r['program'] == r['reader'] for r in rows),
                program_yes_reader_no=[r['id'] for r in rows if r['program'] and not r['reader']],
                program_no_reader_yes=[r['id'] for r in rows if not r['program'] and r['reader']])


def check(run_dir, plan, reader=None, reader_kind=None):
    rows, bad = generated(run_dir)
    scope = in_scope(plan, rows)
    sample = draw(plan, scope)
    result = dict(what='README 3.6, text check: describe only, no bar, enters no reading',
                  plan_version=plan['version'], unreadable_generation_lines=bad,
                  patterns={k: p.pattern for k, p in PATTERN.items()}, generations=len(scope), tables=tables(scope),
                  sample=dict(seed=plan['checks']['seeds']['text_check'], size=len(sample), ids=sample,
                              program={key: scope[key]['states_new'] for key in sample}))
    if reader is not None:
        result['sample']['comparison'] = compare(scope, sample, reader, reader_kind)
    return result, reader_texts(scope, sample)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir')
    parser.add_argument('--out')
    parser.add_argument('--reader')
    parser.add_argument('--reader-kind', choices=('human', 'model_agent'))
    a = parser.parse_args()
    if bool(a.reader) != bool(a.reader_kind):
        raise SystemExit('--reader and --reader-kind go together: say who read the sample')
    plan = json.loads((HERE / 'design.json').read_text(encoding='utf-8'))
    reader = json.loads(Path(a.reader).read_text(encoding='utf-8')) if a.reader else None
    result, texts = check(a.run_dir, plan, reader, a.reader_kind)
    print(json.dumps({k: v for k, v in result.items() if k != 'tables'}, ensure_ascii=False, indent=1))
    print(json.dumps(result['tables']['all'], ensure_ascii=False, indent=1))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, value in (('text_check.json', result), ('text_check_sample.json', texts)):
            (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
        print('written to', out)


if __name__ == '__main__':
    main()
