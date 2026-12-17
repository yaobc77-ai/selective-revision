"""Original row, schedule, truth-table and material checks for the main experiment."""
import argparse
from collections import Counter
from copy import deepcopy
import itertools
import json
from pathlib import Path

from ..rule_revision_composition_v3 import common, materials as generator
from ..weight_update_small_v1 import data, materials as historical
from ..robustness_expansion_v1 import variants
from . import business
from .contract import (RULES, SEEDS, CONDITIONS, ROLES, MAIN_RECIPES, TRANSFER_RECIPES,
                       require, response, format_prompt, visible_count, summarize)
from .independent_oracle import group_truths


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    common.write(path, value)


def role_query(family, rule, role):
    return dict(zip(family['panels'][rule[0]]['roles'], family['panels'][rule[0]]['queries']))[role]


def make_row(family, query, rule, condition, run_id, recipe, seed, *, step=600, slot=None, panel='main'):
    role = data._role(family, rule, query)
    row = data._row(family, query, rule, condition, run_id=run_id, recipe=recipe, checkpoint=step, role=role)
    row.update(seed=seed, boolean_target=row['target'], evaluation_panel=panel)
    gold = group_truths(row)
    row.update(reference_group_truths=gold['group_truths'], group_count=gold['group_count'])
    if slot is not None:
        row.update(step=step, slot=slot, sample_id=f'train:{run_id}:{step}:{slot}')
    else:
        identity = f'eval:{run_id}:{panel}:{condition}:{family["id"]}:{query}:{role}'
        row.update(id=identity, request_id=identity)
    return row


def common_schedule(families, rule, seed, boundary):
    """600 B0, 600 N0, 1200 N1, including both stable classes in N1.

    All512 roots occur in every slot. In slot3 one occurrence per family is
    replaced with its residual query; the noB counterpart has identical
    old/new/final labels. Other N1 positions cover affected and both stable
    roles. The curriculum is new and differs from the earlier dose curve.
    """
    families = sorted(families, key=lambda f: common.digest(['ordered-v1-order', seed, f['id']]))
    occurrences = {f['id']: [] for f in families}
    for step in range(600):
        occurrences[families[(step+384) % 512]['id']].append(step)
    designated = {key: min(steps, key=lambda s: common.digest(['ordered-v1-designated', seed, key, s])) for key, steps in occurrences.items()}
    rid = f'common_{rule}_{seed}_{int(boundary)}'
    batches = []
    for index in range(600):
        batch = []
        for slot, offset in enumerate((0, 128, 256, 384)):
            family = families[(index+offset) % 512]
            condition = ('B0', 'N0', 'N1', 'N1')[slot]
            role = ROLES[(index//512 + slot + index) % 4] if slot < 2 else ('affected', 'stable_true', 'stable_false')[index % 3]
            if slot < 2:
                # No boundary demonstrations in either baseline except in the
                # same old-rule B0/N0 reference examples shared by all arms.
                query = role_query(family, rule, role)
            else:
                query = role_query(family, rule, role)
            selected = slot == 3 and designated[family['id']] == index
            if selected:
                boundary_query, control_query, _ = variants._boundary_and_control(family, rule)
                query = boundary_query if boundary else control_query
            row = make_row(family, query, rule, condition, rid, 'common', seed, step=index+1, slot=slot)
            row.update(boundary_replacement=bool(selected and boundary), matched_candidate=selected)
            batch.append(row)
        batches.append(batch)
    require(sum(r['boundary_replacement'] for b in batches for r in b) == (512 if boundary else 0), 'boundary dose differs')
    if not boundary:
        require(not any(r['condition'] == 'N1' and r['role'] == 'residual' for b in batches for r in b), 'unexpected noB boundary training')
    return batches


def truth_table():
    """One shallow diagnostic family: all16 truth assignments of2x2 facts.

    Assignments share a graph and are not16 independent structural families.
    They supplement the primary nested-DAG panel, never inflate its N.
    """
    families = []
    for bits in itertools.product((0, 1), repeat=4):
        state = {'facts': [{'id': f'f{i}', 'active': bool(v), 'scope': 's0', 'version': 0} for i, v in enumerate(bits)],
                 'results': [{'id': 'r0', 'groups': [['f0', 'f1'], ['f2', 'f3']]}], 'events': [], 'queries': ['r0']}
        labels = {rule: {'r0': generator.execute(state, rule)['r0']} for rule in generator.RULES}
        require(all(labels[rule]['r0'] == generator.independent_execute(state, rule)['r0'] for rule in labels), 'truth-table oracle mismatch')
        identity = 'truth' + ''.join(map(str, bits))
        families.append({'id': identity, 'split': 'truth_diagnostic', 'state': state,
                         'panels': {inner: {'roles': [identity], 'queries': ['r0']} for inner in ('0', '1')},
                         'labels': labels, 'structure_fingerprint': generator.structure_fingerprint(state)})
    return families


def surface_row(row, family, block, recipe):
    row = deepcopy(row)
    if block == 'business':
        render = business.render_training_row if 'sample_id' in row else business.render_eval_row
        row = render(row, family)
        require(list(map(int, row['gold_packets'])) == row['reference_group_truths'], 'business group oracle differs')
        row['natural_language']['prior_graph_exposure'] = ('reused training root' if family['split'] == 'train'
            else 'new oracle-only confirmation root; no model-based selection')
    row['source_prompt_sha256'] = row['prompt_sha256']
    row['prompt'] = format_prompt(row['prompt'], recipe, row['group_count'])
    row['prompt_sha256'] = common.digest(row['prompt'])
    row['structured_target'] = response(row['reference_group_truths'], row['target'], recipe)
    row['answer_text'] = 'true' if row['target'] else 'false'
    require(visible_count(row['prompt']) == row['group_count'], 'visible layout differs from private group count')
    return row


def validate(package):
    run = package['run']; batches = run['batches']; queries = package['evaluation_requests']
    require(run['seed'] in SEEDS and run['rule'] in RULES and len(batches) == 600, 'registered run differs')
    train = [r for b in batches for r in b]
    require(len(train) == 2400 and all(len(b) == 4 for b in batches), '600x4 training required')
    require(len({r['sample_id'] for r in train}) == 2400, 'duplicate training identity')
    require(not ({r['family_id'] for r in train} & {r['family_id'] for r in queries}), 'train/eval identities overlap')
    for step, batch in enumerate(batches, 1):
        require(all(r['step'] == step and r['slot'] == slot for slot, r in enumerate(batch)), 'schedule positions differ')
    for row in train + queries:
        require(row['seed'] == run['seed'] and row['run_id'] == run['run_id'], 'seed/run identity differs')
        require(row['target'] == (row['new_target'] if row['condition'] in ('N1', 'FNEW') else row['old_target']), 'condition target differs')
        require(row['structured_target'] == response(row['reference_group_truths'], row['target'], run['recipe']), 'response target differs')
        require(row['prompt_sha256'] == common.digest(row['prompt']), 'prompt hash differs')
        require(visible_count(row['prompt']) == row['group_count'], 'visible group count differs')
    summarize(queries, [], run['recipe'])
    classes = Counter(r['target'] for r in train)
    if run['recipe'] == 'direct_B_balanced':
        require(classes == {0: 1200, 1: 1200}, 'strict raw1:1 balance differs')
    return {'training_presentations': 2400, 'evaluation_queries': len(queries), 'classes': dict(classes),
            'condition_role_counts': dict(Counter(r['condition']+'/'+r['role'] for r in train)),
            'boundary_presentations': sum(r['boundary_replacement'] for r in train),
            'boundary_roots': len({r['family_id'] for r in train if r['boundary_replacement']}),
            'N1_gold_counts': dict(Counter(str(r['target']) for r in train if r['condition'] == 'N1'))}
