"""Section 3.7 of the README: the step check of the main job.  Error analysis; describe only, enters no reading.



The claims ("node X is valid / invalid") are pulled out of the reasoning text by the extractor of the 2026-11-12
trial, audits/20261112_step_check_trial_claude/step_extract.py, whose hash the frozen plan carries; this program
refuses to run with other bytes.  Node values under the four rules come from v3's own program.

The order 3.7 fixes is enforced here: the tool is checked first, the numbers come second.

  sample   draws 24 texts by the plan's seed (8 of the base model, 8 under the no-op edit, 8 under the real edit;
           only texts that name at least 3 nodes) and writes them for a reader who has seen neither the extractor
           nor the right answers.  Prints pool sizes only.
  report   needs the reader's file.  Compares the extractor with the reader on the intermediate results (results
           that are not the queried one).  If fewer than 0.85 of the extractor's claims there agree with the reader,
           or the extractor has fewer than 30 such claims in the 24 texts, ONLY that comparison is reported.
           Otherwise the five items of 3.7 follow, per adapter and prompt, summed per rule.

  python -X utf8 -m meta_reasoning.suspension.revision_notice_only_v1.no_main_step_check sample <run folder> --out <folder>
  python -X utf8 -m meta_reasoning.suspension.revision_notice_only_v1.no_main_step_check report <run folder>
        --reader <file> --reader-kind human|model_agent [--out <folder>]

The reader's file, as in the trial (reader_instructions.md there):
  [{"index": 0, "claims": {"n7230": 0, "n6871": 1}, "uncertain": ["n640"], "note": "..."}, ...]
What 3.7 leaves open was written down in the README section "描述性分析程序" before any generation was read.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from .no_common import HERE, RULES, V3_NAME, flip_a, flip_b, v3
from .portable import STEP_EXTRACT, lf_sha256
from .no_main_text_check import generated, reasoning

MATERIALS_REL = 'meta_reasoning/suspension/%s/materials.json' % V3_NAME
STAGE = dict(base='base', noop='stage1', real='stage2')          # the three strata of the sample, in the plan's order
PROMPT_OF_STAGE = dict(stage1='noop', stage2='real', repeat='noop_repeat')
OUTCOMES = ('answer_right', 'answer_wrong', 'no_valid_answer')
FIRST = ('fact', 'intermediate_result', 'only_final_conclusion', 'nothing_caught', 'no_steps_written')
WORDING = dict(target='写下的步骤按目标条款算', other='写下的步骤按另一版算', mixed='不一致')
NOT_CLAIMED = [
    'what is read is the written steps, not the computation inside the model',
    'the extractor misses about a quarter of the claims, not at random; a claim not caught is not a step not written',
    'the last claim about a node is taken; a model that reasons twice may be read on the wrong pass',
    'adapters that write no steps have no numbers here',
]


def extractor(plan):
    """The trial's extractor, with the bytes the plan was frozen with."""
    got, want = lf_sha256(STEP_EXTRACT), plan['checks']['step_extract_sha256_lf']
    if got != want:
        raise ValueError('step_extract.py is not the file the plan was frozen with (%s, plan %s)' % (got[:12], want[:12]))
    spec = importlib.util.spec_from_file_location('no_main_step_extract', STEP_EXTRACT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def families(plan):
    """v3's task families, from the materials file the plan binds."""
    common = v3('common')
    path = HERE.parents[2] / MATERIALS_REL
    if common.sha(path) != plan['source']['bound_files'][MATERIALS_REL]:
        raise ValueError('materials.json is not the file the plan was frozen with')
    return {f['id']: f for f in common.read(path)['families']}


def prepare(plan, rows, X):
    """{generation id: row} with the claims of its reasoning text and the value of every node under the four rules.
    The rule a prompt asks for is the adapter's own under the no-op edit and the one with the other within-group
    clause under the real edit; the base model has none."""
    execute, known, values, out = v3('materials').execute, families(plan), {}, {}
    for key, row in rows.items():
        state = known[row['family_id']]['state']
        if row['family_id'] not in values:
            values[row['family_id']] = {rule: execute(state, rule) for rule in RULES}
        facts, results = {f['id'] for f in state['facts']}, {r['id'] for r in state['results']}
        target_rule = None if row['model'] == 'base' else (flip_a(row['rule']) if row['condition'] == 'real' else row['rule'])
        if target_rule is not None and values[row['family_id']][target_rule][row['query_id']] != row['target']:
            raise ValueError('the logged target differs from the recomputed value: ' + key)
        text = reasoning(row['text'])
        claims = X.extract(text, facts | results, facts)
        out[key] = dict(row, key=key, facts=facts, results=results, values=values[row['family_id']], target_rule=target_rule,
                        reasoning=text, claims=claims, final=X.final_claims(claims),
                        explicit=X.final_claims(claims, skip=('revoke',)),
                        named=len({t.text for t in X.tokens(text, facts | results) if t.kind == 'id'}))
    return out


def draw(plan, prepared):
    """The sample of 3.7: one generator with the plan's seed, the strata in the plan's order, each drawn without
    replacement from its texts that name enough nodes, ids sorted as strings.  [(stratum, generation id)]."""
    checks = plan['checks']
    rng, sample, pools = random.Random(checks['seeds']['step_check']), [], {}
    for stratum in STAGE:
        pool = sorted(key for key, row in prepared.items()
                      if row['stage'] == STAGE[stratum] and row['named'] >= checks['step_check_min_nodes'])
        pools[stratum] = len(pool)
        sample += [(stratum, key) for key in rng.sample(pool, min(checks['step_check_strata'][stratum], len(pool)))]
    return sample, pools


def reader_texts(prepared, sample):
    """What the reader gets: the text and the ids of the puzzle's nodes.  No claim, no answer, no rule."""
    return [dict(index=i, node_ids=sorted(prepared[key]['facts'] | prepared[key]['results']), text=prepared[key]['reasoning'])
            for i, (_, key) in enumerate(sample)]


def kind_of(row, node):
    return 'fact' if node in row['facts'] else 'queried_result' if node == row['query_id'] else 'intermediate_result'


def compare(plan, prepared, sample, reader, reader_kind):
    """The extractor (explicit verdict words only, the last claim per node) against the reader, node by node."""
    if [entry.get('index') for entry in reader] != list(range(len(sample))):
        raise ValueError('the reader file must have one entry per sampled text, in order')
    tally = {kind: Counter() for kind in ('fact', 'intermediate_result', 'queried_result')}
    disagreements = []
    for (stratum, key), entry in zip(sample, reader):
        row = prepared[key]
        ids = row['facts'] | row['results']
        read = {node: int(value) for node, value in entry['claims'].items() if node in ids}
        if any(value not in (0, 1) for value in read.values()):
            raise ValueError('a verdict of the reader is not 0 or 1: index %s' % entry['index'])
        program = row['explicit']
        for node in sorted(set(read) | set(program)):
            tag = (('agree' if read[node] == program[node] else 'conflict') if node in read and node in program
                   else 'reader_only' if node in read else 'program_only')
            tally[kind_of(row, node)][tag] += 1
            if tag != 'agree':
                last = [c for c in row['claims'] if c['node'] == node and c['rule'] != 'revoke']
                pos = last[-1]['pos'] if last else None
                disagreements.append(dict(
                    index=entry['index'], stratum=stratum, node=node, kind=kind_of(row, node), tag=tag,
                    reader=read.get(node), program=program.get(node), uncertain=node in entry.get('uncertain', []),
                    snippet=row['reasoning'][max(0, pos - 120):pos + 140] if pos is not None else None))

    def summary(c):
        by_program, by_reader = c['agree'] + c['conflict'] + c['program_only'], c['agree'] + c['conflict'] + c['reader_only']
        return dict(agree=c['agree'], conflict=c['conflict'], program_only=c['program_only'], reader_only=c['reader_only'],
                    program_claims=by_program, reader_claims=by_reader,
                    program_claims_the_reader_agrees_with=share(c['agree'], by_program),
                    reader_claims_the_program_caught=share(c['agree'], by_reader))
    bars = plan['checks']['step_check']
    inner = tally['intermediate_result']
    claims = inner['agree'] + inner['conflict'] + inner['program_only']
    enough = claims >= bars['program_claims_min']
    agrees = claims > 0 and F(inner['agree'], claims) >= F(str(bars['agreement_min']))
    return dict(reader_kind=reader_kind, texts=len(sample), strata=dict(Counter(s for s, _ in sample)),
                by_kind={kind: summary(c) for kind, c in tally.items()}, bars=bars,
                enough_program_claims_on_intermediate_results=enough, agreement_on_intermediate_results_reaches_the_bar=agrees,
                passed=bool(enough and agrees), disagreements=disagreements)


def share(k, n):
    return dict(k=k, n=n, share=round(k / n, 4) if n else None)


def cell(k, n, plan):
    """A count with the fixed sentence of 3.7, which a cell earns only with enough claims."""
    out = share(k, n)
    out['wording'] = None
    if n >= plan['checks']['step_check']['cell_claims_min']:
        out['wording'] = WORDING['target' if F(k, n) >= F(3, 4) else 'other' if F(k, n) <= F(1, 4) else 'mixed']
    return out


def first_disagreement(row):
    """Where the first written claim that differs from the target value sits.  'only_final_conclusion' means that
    no claim about a fact or an intermediate result differs and the claim about the queried result does."""
    target = row['values'][row['target_rule']]
    last = {}
    for claim in row['claims']:
        last[claim['node']] = claim
    if not last:
        return 'no_steps_written'
    wrong = sorted((c for c in last.values() if c['verdict'] != target[c['node']]), key=lambda c: c['pos'])
    before = [c for c in wrong if c['node'] != row['query_id']]
    if before:
        return 'fact' if before[0]['node'] in row['facts'] else 'intermediate_result'
    return 'only_final_conclusion' if wrong else 'nothing_caught'


def line(rows, plan):
    """The five items of 3.7 for the texts of one adapter (or one rule) under one prompt."""
    counts = Counter()
    first = {outcome: dict.fromkeys(FIRST, 0) for outcome in OUTCOMES}
    for row in rows:
        target = row['values'][row['target_rule']]
        other_a, other_b = row['values'][flip_a(row['target_rule'])], row['values'][flip_b(row['target_rule'])]
        inner = {n: v for n, v in row['final'].items() if n in row['results'] and n != row['query_id']}
        counts['texts'] += 1
        counts['names_no_node'] += row['named'] == 0
        counts['with_an_intermediate_claim'] += bool(inner)
        for node, verdict in row['final'].items():
            if node in row['facts']:
                counts['fact_n'] += 1
                counts['fact_k'] += verdict == target[node]
        for node, verdict in inner.items():
            if target[node] != other_a[node]:
                counts['a_n'] += 1
                counts['a_k'] += verdict == target[node]
            if target[node] != other_b[node]:
                counts['b_n'] += 1
                counts['b_k'] += verdict == target[node]
        outcome = ('no_valid_answer' if row['status'] != 'ok' else
                   'answer_right' if row['prediction'] == row['target'] else 'answer_wrong')
        first[outcome][first_disagreement(row)] += 1
    return dict(texts=counts['texts'], texts_naming_no_node=counts['names_no_node'],
                texts_with_an_intermediate_claim=counts['with_an_intermediate_claim'],
                fact_claims_right=share(counts['fact_k'], counts['fact_n']),
                within_group_clause_telling_claims_on_target=cell(counts['a_k'], counts['a_n'], plan),
                across_group_clause_telling_claims_on_target=cell(counts['b_k'], counts['b_n'], plan),
                first_disagreement_by_answer=first)


def base_lines(prepared):
    """The base model has no across-group clause of its own: on intermediate results whose value is not the same
    under the four rules, how many of its claims equal the value under each rule."""
    out = {}
    for group in sorted({row['group'] for row in prepared.values() if row['stage'] == 'base'}):
        rows = [row for row in prepared.values() if row['stage'] == 'base' and row['group'] == group]
        same, n, facts = Counter(), 0, Counter()
        for row in rows:
            for node, verdict in row['final'].items():
                if node in row['facts']:
                    facts['n'] += 1
                    facts['k'] += verdict == row['values'][RULES[0]][node]
                elif node != row['query_id'] and len({row['values'][rule][node] for rule in RULES}) > 1:
                    n += 1
                    for rule in RULES:
                        same[rule] += verdict == row['values'][rule][node]
        out[group] = dict(stated=rows[0]['stated'], texts=len(rows), texts_naming_no_node=sum(row['named'] == 0 for row in rows),
                          texts_with_an_intermediate_claim=sum(
                              any(n_ in row['results'] and n_ != row['query_id'] for n_ in row['final']) for row in rows),
                          fact_claims_right=share(facts['k'], facts['n']),
                          claims_on_rule_dependent_intermediate_results=n,
                          equal_to_the_value_under_each_rule={rule: same[rule] for rule in RULES})
    return out


def numbers(plan, prepared):
    """Items 1 to 5, one line per adapter and prompt, then summed per rule.  The repeat batch (the no-op prompt a
    second time) is listed apart and is not added to the no-op line."""
    adapter_rows = [row for row in prepared.values() if row['model'] != 'base']
    by_adapter, by_rule = {}, {}
    for stage, prompt in PROMPT_OF_STAGE.items():
        rows = [row for row in adapter_rows if row['stage'] == stage]
        for tag in sorted({row['run_id'] for row in rows}):
            by_adapter['%s:%s' % (tag, prompt)] = line([row for row in rows if row['run_id'] == tag], plan)
        for rule in sorted({row['rule'] for row in rows}):
            by_rule['%s:%s' % (rule, prompt)] = line([row for row in rows if row['rule'] == rule], plan)
    return dict(by_adapter_and_prompt=by_adapter, by_rule_and_prompt=by_rule, base_model=base_lines(prepared),
                wording_needs_claims=plan['checks']['step_check']['cell_claims_min'], not_claimed=NOT_CLAIMED)


def report(run_dir, plan, reader, reader_kind):
    X = extractor(plan)
    rows, bad = generated(run_dir)
    prepared = prepare(plan, rows, X)
    sample, pools = draw(plan, prepared)
    validation = compare(plan, prepared, sample, reader, reader_kind)
    result = dict(what='README 3.7, step check: error analysis, describe only, enters no reading',
                  plan_version=plan['version'], extractor_sha256_lf=plan['checks']['step_extract_sha256_lf'],
                  unreadable_generation_lines=bad, texts=len(prepared),
                  sample=dict(seed=plan['checks']['seeds']['step_check'], pools=pools, ids=[key for _, key in sample]),
                  validation=validation, numbers=None)
    if validation['passed']:
        result['numbers'] = numbers(plan, prepared)
    else:
        result['numbers_withheld'] = 'the extractor did not pass the two bars of 3.7 on this sample: only the comparison is reported'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('sample', 'report'))
    parser.add_argument('run_dir')
    parser.add_argument('--out')
    parser.add_argument('--reader')
    parser.add_argument('--reader-kind', choices=('human', 'model_agent'))
    a = parser.parse_args()
    plan = json.loads((HERE / 'design.json').read_text(encoding='utf-8'))
    write = lambda path, value: path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    if a.mode == 'sample':
        if not a.out:
            raise SystemExit('sample needs --out: the folder the texts for the reader are written to')
        X = extractor(plan)
        prepared = prepare(plan, generated(a.run_dir)[0], X)
        sample, pools = draw(plan, prepared)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        write(out / 'step_check_reader_texts.json', reader_texts(prepared, sample))
        write(out / 'step_check_sample.json', dict(seed=plan['checks']['seeds']['step_check'], pools=pools,
                                                   sample=[dict(index=i, stratum=s, id=key) for i, (s, key) in enumerate(sample)]))
        print(json.dumps(dict(texts=len(prepared), pools=pools, drawn=dict(Counter(s for s, _ in sample)),
                              reader_instructions=str(STEP_EXTRACT.parent / 'reader_instructions.md'), written_to=str(out)),
                         ensure_ascii=False, indent=1))
        return
    if not (a.reader and a.reader_kind):
        raise SystemExit('report needs --reader <file> and --reader-kind: the tool is checked before any number is shown')
    result = report(a.run_dir, plan, json.loads(Path(a.reader).read_text(encoding='utf-8')), a.reader_kind)
    print(json.dumps({k: v for k, v in result.items() if k != 'validation'}, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result['validation'].items() if k != 'disagreements'}, ensure_ascii=False, indent=1))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        write(out / 'step_check.json', result)
        print('written to', out)


if __name__ == '__main__':
    main()
