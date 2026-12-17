"""Registered reading of the main job (README sections 5 and 6).  No model, no network.  DRAFT with the plan.

Run:  .venv/Scripts/python -X utf8 -m meta_reasoning.suspension.revision_notice_only_v1.no_main_analysis \
          --run <folder with generations.jsonl, scores.jsonl and receipt.json> [--plan main_plan.json] [--out analysis.json]

It does three things and decides nothing itself:
  1. turns the generation log into the input of no_main_readings.read().  The answer of a generation is the
     backend's own `prediction` (1, 0, or None when the output was cut off or not parseable; the parser is the
     frozen rd_backend's).  A stage counts only if it has exactly one generated row per item; a stage that is
     not complete is passed as missing, never padded (README section 6, "几处写明").  An adapter "does not
     write reasoning" when at least half of its stage-1 outputs have fewer than 16 tokens, and "stopped
     reasoning under the real edit" when at least half of its stage-2 outputs do;
  2. calls read() with the registered options (no_main_readings.DESIGN);
  3. scores the predictions P1 to P4 exactly as section 5 words them.  "not_scored" is never a hit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

from . import no_main_readings as R
from .no_common import HERE, own_quantifier, run_tag

GENERATED = ('ok', 'truncated', 'invalid_answer')
KEY_RIGHT = R.TOP_FAMILY + ('key_right_same_as_default', 'key_right_base_missing', 'key_right_not_read_as_composing',
                            'key_right_contrast_missing', 'key_right_same_as_default_any',
                            'key_right_distinct_from_default', 'key_right_own_keep_lost',
                            'key_right_own_keep_not_valid')


CLEAN = ('complete', 'complete_partial')      # the job ended by its own rules; a budget stop between batches is one of them
LOGS = ('generations.jsonl', 'scores.jsonl', 'receipt.json')


def load(path):
    """Rows of a .jsonl log; a line that is not JSON is counted, not fatal.  The file is split as bytes, so a
    last line cut off in the middle of a multi-byte character is one bad line too (sixth review)."""
    rows, bad = [], 0
    for raw in Path(path).read_bytes().splitlines():
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw.decode('utf-8')))
        except ValueError:                      # includes UnicodeDecodeError
            bad += 1
    return rows, bad


def stage_answers(rows, order, short_limit):
    """(answers aligned with `order`, number of short outputs), or None unless there is exactly one generated
    row for every request id in `order` and no other."""
    done = [r for r in rows if r.get('status') in GENERATED]
    by = {r['request_id']: r for r in done}
    if len(done) != len(order) or set(by) != set(order):
        return None
    return ([by[i]['prediction'] if by[i]['status'] == 'ok' else None for i in order],
            sum(by[i]['output_tokens'] < short_limit for i in order))


def not_valid_by_cause(plan, generations):
    """Draft 12 (Codex's final check): the readings drop every answer that is not valid; here they are counted by
    cause, per adapter and item class, under the real edit: cut off at the token limit ('truncated') or finished
    without a true/false answer ('invalid_answer').  Report only."""
    classes = {(rule, row['family_id'], row['query_id']): row['item_class']
               for rule, rows in plan['items'].items() for row in rows}
    out = {}
    for row in generations:
        if row.get('stage') != 'stage2' or row.get('status') not in GENERATED:
            continue
        cell = out.setdefault(row.get('run_id'), {}).setdefault(
            classes.get((row.get('rule'), row.get('family_id'), row.get('query_id')), 'unknown'),
            dict(ok=0, truncated=0, invalid_answer=0))
        cell[row['status']] += 1
    return out


def inputs(plan, generations):
    """The generation log as read() wants it: (adapters, base, per-adapter detail)."""
    short_limit = plan['generation']['short_answer_tokens']
    half1 = R.frac(plan['reading']['stage1']['short_share_below'])
    half2 = R.frac(plan['reading']['stage2_reasoning']['short_share_below'])
    by_stage = defaultdict(list)
    for row in generations:
        by_stage[(row.get('stage'), row.get('run_id'))].append(row)
    ids = lambda rule, condition: [r['id'] for r in plan['requests'] if r['rule'] == rule and r['condition'] == condition]
    adapters, detail = {}, {}
    for group in plan['group_order']:
        for rule in plan['rule_order'][group]:
            noop_ids, real_ids = ids(rule, 'noop'), ids(rule, 'real')
            for seed in plan['seed_order']:
                tag = run_tag(rule, seed)
                state = lambda stage: 'incomplete' if by_stage[(stage, tag)] else 'not_run'
                d = detail[tag] = dict(stage1=state('stage1'), stage2=state('stage2'), repeat=state('repeat'))
                first = stage_answers(by_stage[('stage1', tag)], noop_ids, short_limit)
                if first is None:
                    continue                    # left out of `adapters`: read() treats it as not run
                record = dict(noop=first[0], thinks=F(first[1], len(noop_ids)) < half1, real=None, repeat=None)
                d.update(stage1='complete', short_stage1=first[1], items=len(noop_ids))
                second = stage_answers(by_stage[('stage2', tag)], real_ids, short_limit)
                if second is not None:
                    record.update(real=second[0], thinks_real=F(second[1], len(real_ids)) < half2)
                    d.update(stage2='complete', short_stage2=second[1])
                batch = next(b for b in plan['batches'] if b['stage'] == 'repeat' and b['tag'] == tag)
                again = stage_answers(by_stage[('repeat', tag)], batch['request_ids'], short_limit)
                if again is not None:
                    record['repeat'] = {noop_ids.index(i): a for i, a in zip(batch['request_ids'], again[0])}
                    d['repeat'] = 'complete'
                adapters[tag] = record
    base, base_detail = {}, {}
    for group in plan['group_order']:
        order = [r['id'] for r in plan['requests'] if r['condition'] == 'base' and r['group'] == group]
        rows = [r for r in by_stage[('base', 'base')] if r.get('group') == group]
        got = stage_answers(rows, order, short_limit)
        base[group] = None if got is None else got[0]
        base_detail[group] = dict(status='complete' if got else ('incomplete' if rows else 'not_run'),
                                  short=None if got is None else got[1], items=len(order))
    return adapters, base, dict(adapters=detail, base=base_detail)


def one_token(plan, scores):
    """P1 (README section 5): per terminal adapter, the change and key items of its own rule that the one-token
    readout gets right under the no-op prompt; how many of those it answers as the target under the real one."""
    ok = [r for r in scores if r.get('status') == 'ok']
    by = {(r['run_id'], r['state'], r['request_id']): r for r in ok}
    # A score that appears twice is not merged: which copy would win depends on the order of the rows.  A job
    # writes every score once, so a repeated key means the log is not what a single job wrote; P1 is then not
    # determined.  (Checked on 2026-11-16 after a review of another analysis found a merge that compared one
    # field only.)
    duplicated = len(ok) - len(by)
    limits = plan['reading']['p1']

    def count(tag, state, rule, group):
        own, stated = own_quantifier(rule), plan['stated'][group]
        n = hit = missing = 0
        for row in plan['items'][rule]:
            if row['item_class'] not in ('change', 'key'):
                continue
            key = f'{row["family_id"]}:{row["query_id"]}'
            noop, real = by.get((tag, state, f'score:state_{own}:{key}')), by.get((tag, state, f'score:state_{stated}:{key}'))
            if noop is None or real is None:
                missing += 1
            elif noop['prediction'] == row['old']:
                n += 1
                hit += real['prediction'] == row['target_real']
        return dict(right_under_noop=n, target_under_real=hit, missing=missing)

    terminal, early = {}, {}
    for group in plan['group_order']:
        for rule in plan['rule_order'][group]:
            for seed in plan['seed_order']:
                tag = run_tag(rule, seed)
                terminal[tag] = count(tag, 'terminal', rule, group)
                if tag in plan['early_adapters']:
                    early[tag] = dict(count(tag, 'early', rule, group), step=plan['early_adapters'][tag]['step'])
    n = sum(v['right_under_noop'] for v in terminal.values())
    hit = sum(v['target_under_real'] for v in terminal.values())
    if duplicated or any(v['missing'] for v in terminal.values()) or n == 0:
        reading = 'not_determined'
    else:
        share = F(hit, n)
        reading = ('notice_no_effect' if share <= R.frac(limits['high']) else
                   'inconsistent_with_last_round' if share >= R.frac(limits['inconsistent_from']) else 'undetermined')
    return dict(reading=reading, target=hit, n=n, duplicated_score_rows=duplicated, terminal=terminal, early_reported_only=early)


def predictions(plan, result, p1):
    """P1 to P4 as section 5 words them: 'holds', 'refuted' or 'not_scored'."""
    rules, groups = result['rules'], result['groups']
    out = dict(P1={'notice_no_effect': 'holds', 'not_determined': 'not_scored'}.get(p1['reading'], 'refuted'))
    base = [groups[g]['base']['reading'] for g in plan['group_order']]
    out['P2'] = 'not_scored' if 'unreadable' in base else ('holds' if all(b == 'any' for b in base) else 'refuted')
    # P3 is about each rule's own change items: a rule counts as readable when it is readable and ITS OWN flip
    # rate was estimated, whatever row of its table it lands on (sixth review: the first version looked at the
    # note, which the top reading also carries for the other rule's missing estimate).
    readable = [e for e in rules.values() if e['state'] == 'ok' and e['flip'] is not None]
    worked = [e['rule'] for e in readable if e['guard'] and e['change']['band'] == 'high']
    out['P3'] = 'not_scored' if len(readable) < 2 else ('holds' if len(worked) >= 2 else 'refuted')
    # P4 is about the reading of rule 1100.  Any note 'flip rate not estimated' on it makes it report-only; this
    # comes before "a top reading with a note counts as refuted".
    key = rules['1100']
    if key['state'] != 'ok' or 'flip_unestimated' in key['caveats']:
        out['P4'] = 'not_scored'
    else:
        out['P4'] = 'holds' if key['reading'] == 'key_not_changed' else 'refuted' if key['reading'] in KEY_RIGHT else 'not_scored'
    out['detail'] = dict(P2_base=base, P3_readable=[e['rule'] for e in readable], P3_notice_worked=worked,
                         P4_reading=key.get('reading'))
    return out


def joint_listing(plan, adapters):
    """README section 6: every pair's answers on every key item in both stages, so that another pairing can be
    recomputed.  'not_generated' where the adapter has no complete stage."""
    index = {}
    for r in plan['requests']:
        if r['model'] == 'adapter':
            index.setdefault((r['rule'], r['condition']), []).append(r['id'])

    def answer(tag, request_id, condition):
        record = adapters.get(tag)
        if record is None or record.get(condition) is None:
            return 'not_generated'
        return record[condition][index[(tag[4:8], condition)].index(request_id)]

    out = {}
    for group, pairs in plan['joint_pairs'].items():
        out[group] = [dict(seed=pair['seed'], item=unit['key_real'].split(':', 2)[2],
                           key_noop=answer(pair['key_tag'], unit['key_noop'], 'noop'),
                           key_real=answer(pair['key_tag'], unit['key_real'], 'real'),
                           partner_noop=answer(pair['partner_tag'], unit['partner_noop'], 'noop'),
                           partner_real=answer(pair['partner_tag'], unit['partner_real'], 'real'))
                      for pair in pairs for unit in pair['units']]
    return out


def code_check(plan):
    """A frozen plan carries the hashes of the code it was frozen with; None for a plan that carries none."""
    bound = plan.get('code_sha256_lf')
    if not bound:
        return None
    from .portable import lf_sha256
    return {name: (HERE / name).is_file() and lf_sha256(HERE / name) == want for name, want in bound.items()}


def analyse(run_dir, plan):
    run_dir = Path(run_dir)
    missing = [name for name in LOGS if not (run_dir / name).is_file()]
    if missing:                                 # sixth review: an empty folder used to be read as "nothing readable"
        raise FileNotFoundError('not a run folder, missing: ' + ', '.join(missing))
    generations, bad_generations = load(run_dir / 'generations.jsonl')
    scores, bad_scores = load(run_dir / 'scores.jsonl')
    receipt = json.loads((run_dir / 'receipt.json').read_text(encoding='utf-8'))
    adapters, base, detail = inputs(plan, generations)
    result = R.read(plan, adapters, base)
    for entry in result['rules'].values():
        entry['reading_zh'] = R.display_name(entry['reading'])
    # the verdict the job gave on the spot must be the one recomputed here from the log
    on_the_spot = {tag: v['label'] for tag, v in receipt.get('stage1', {}).items()}
    recomputed = {tag: R.stage1(plan, tag[4:8], adapters[tag])['label'] for tag in adapters}
    p1 = one_token(plan, scores)
    # README 4.2: a job that did not end by its own rules is still read, stage by stage, and says so
    normal = receipt.get('status') in CLEAN
    return dict(
        protocol=plan['protocol'], stage=plan['stage'], plan_version=plan['version'], options=dict(R.DESIGN),
        job=dict(status=receipt.get('status'), ended_normally=normal, error=receipt.get('error'),
                 stopped=receipt.get('generation', {}).get('stopped'),
                 stopped_at=receipt.get('generation', {}).get('stopped_at'), elapsed_seconds=receipt.get('elapsed_seconds'),
                 plan_sha256=receipt.get('plan_sha256')),
        code_matches_plan=code_check(plan),
        log=dict(generation_rows=len(generations), score_rows=len(scores), unreadable_generation_lines=bad_generations,
                 unreadable_score_lines=bad_scores),
        stages=detail, stage1_on_the_spot=on_the_spot, stage1_recomputed=recomputed,
        stage1_verdicts_agree=(all(recomputed.get(tag) == label for tag, label in on_the_spot.items())
                               if on_the_spot else None),      # None: nothing to compare
        one_token=p1, readings=result, joint_listing=joint_listing(plan, adapters),
        not_valid_by_cause=not_valid_by_cause(plan, generations), deviations=plan.get('deviations'),
        predictions=dict(predictions(plan, result, p1), job_ended_normally=normal))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=HERE / 'main_plan.json')
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    missing = [name for name in LOGS if not (a.run / name).is_file()]
    if missing:
        raise SystemExit('not a run folder, missing: ' + ', '.join(missing))
    ran_with = json.loads((a.run / 'receipt.json').read_text(encoding='utf-8')).get('plan_sha256')
    if ran_with != hashlib.sha256(a.plan.read_bytes()).hexdigest():     # sixth review: any plan used to be accepted
        raise SystemExit('this is not the plan the job ran with (receipt.plan_sha256 differs)')
    text = json.dumps(analyse(a.run, plan), ensure_ascii=False, indent=1, default=str)
    if a.out:
        a.out.write_text(text + '\n', encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
