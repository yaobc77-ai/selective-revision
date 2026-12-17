"""Materialize identical eight-example schedules for four objective controls."""
from collections import Counter
from copy import deepcopy
import hashlib
import random

from .objective_methods import GROUPS, METHODS, group_of
from ..rule_revision_composition_v3.common import digest


def build(source, method):
    if method not in METHODS or source['train_mode'] != 'lora' or source['loss_mode'] != 'erm':
        raise ValueError('frozen LoRA ERM source and registered objective required')
    rows = [row for batch in source['run']['batches'] for row in batch]
    pools = {key:{} for key in ('B0','N0','affected','residual','stable_true','stable_false')}
    for row in rows:
        key = row['condition'] if row['condition'] in ('B0','N0') else row['role']
        if key not in pools:raise ValueError('unexpected source training condition')
        identity = (row['family_id'],row['query_id'],row['condition'])
        if identity in pools[key] and pools[key][identity]['prompt_sha256'] != row['prompt_sha256']:
            raise ValueError('same semantic training case has conflicting source prompts')
        pools[key][identity] = row
    if any(not pool for pool in pools.values()):raise ValueError('all six source strata required')
    # Sorting by semantic identity gives symbolic/business variants identical draws.
    seed = source['run']['seed']
    sequences = {}
    positions = Counter()
    rngs = {}
    for key,pool in pools.items():
        sequences[key] = [pool[item] for item in sorted(pool)]
        rngs[key] = random.Random(int(hashlib.sha256(f'method-v1:{seed}:{key}'.encode()).hexdigest()[:16],16))
    def take(key):
        index = positions[key] % len(sequences[key])
        if index == 0:rngs[key].shuffle(sequences[key])
        positions[key] += 1
        return deepcopy(sequences[key][index])
    package = deepcopy(source)
    if 'language_binding' in package:
        package['source_language_binding'] = deepcopy(package['language_binding'])
        package['language_binding']['training_slots_unchanged'] = False
        package['language_binding']['same_method_schedule_across_surfaces'] = True
    run = package['run']
    source_id = run['run_id']
    package['source_run_metadata'] = {k:deepcopy(v) for k,v in run.items() if k != 'batches'}
    run_id = source_id+'__objective_'+method
    run.update(run_id=run_id, recipe='matched_eight_example_methods', objective_method=method,
               source_method_material_run_id=source_id, old_sampling_reused=False,
               arm=method, reference_run_id=source_id+'__objective_balanced_erm')
    run.pop('prefix_coverage',None)
    run['batches'] = []
    semantic_schedule = []
    for step in range(1,601):
        keys = (['B0','B0'] if (step-1)%3 == 0 else ['B0','N0'])+[
            'affected','affected','residual','residual','stable_true','stable_false']
        batch = []
        for slot,key in enumerate(keys):
            row = take(key)
            row['source_sample_id'] = row['sample_id']
            row.update(run_id=run_id,step=step,checkpoint=step,slot=slot,
                       sample_id=f'{run_id}:step{step}:slot{slot}',recipe=run['recipe'],
                       method_group=group_of(row),arm=method,
                       reference_run_id=run['reference_run_id'])
            batch.append(row)
            semantic_schedule.append([step,slot,row['family_id'],row['query_id'],row['condition'],row['target']])
        run['batches'].append(batch)
    for row in package['evaluation_requests']:
        row.update(source_request_id=row['id'],run_id=run_id,recipe=run['recipe'])
        row['id'] = row['id']+'__objective_'+method
        row['request_id'] = row['id']
    run['world_query_sequence_sha256'] = digest(semantic_schedule)
    package.update(schema='robustness-method-material-v1',block='matched_objective_methods',loss_mode=method,
        method_contract={'group_order':list(GROUPS),'groups_per_step':4,'examples_per_group':2,
            'presentations_per_step':8,'optimizer_opportunities':600,'total_presentations':4800,
            'matched_schedule_sha256':digest(semantic_schedule),'GroupDRO_eta':.01,
            'projection_seed_base':17011,'gradient_norm_squared_threshold':1e-20,
            'all_raw_nearzero_policy':'skip optimizer update in every arm; record separately',
            'diagnostics_frequency':'every step, every arm receives the same four group gradients',
            'old_B0_to_N0_presentations':[800,400],'static_weights':[.75,1/12,1/12,1/12],
            'historical_600x4_is_not_matched_control':True,'tuned_on_test':False,
            'scientific_claim':'matched objective comparison on synthetic symbolic/business variants'})
    package['receipt']={'source_run_id':source_id,'method':method,'status':'CPU_prepared_not_executed',
                        'source_training_presentations':2400,'new_training_presentations':4800}
    validate(package)
    return package


def validate(package):
    if package.get('schema') != 'robustness-method-material-v1' or package.get('loss_mode') not in METHODS:
        raise ValueError('registered method material required')
    run = package['run']
    contract = package['method_contract']
    if (package.get('train_mode') != 'lora' or run.get('objective_method') != package['loss_mode']
            or contract.get('group_order') != list(GROUPS) or contract.get('examples_per_group') != 2
            or contract.get('GroupDRO_eta') != .01 or contract.get('projection_seed_base') != 17011
            or contract.get('gradient_norm_squared_threshold') != 1e-20
            or contract.get('static_weights') != [.75,1/12,1/12,1/12]
            or contract.get('groups_per_step') != 4
            or contract.get('presentations_per_step') != 8
            or contract.get('optimizer_opportunities') != 600
            or contract.get('total_presentations') != 4800
            or contract.get('old_B0_to_N0_presentations') != [800,400]):
        raise ValueError('method hyperparameter/group contract differs')
    if len(run['batches']) != 600:raise ValueError('600 method optimizer opportunities required')
    schedule = []
    counts = Counter()
    for step,batch in enumerate(run['batches'],1):
        if len(batch) != 8 or Counter(group_of(row) for row in batch) != Counter(dict.fromkeys(GROUPS,2)):
            raise ValueError('each method step needs exactly two examples of all four groups')
        stable = [row['role'] for row in batch if group_of(row)=='stable']
        if sorted(stable) != ['stable_false','stable_true']:raise ValueError('stable labels must stay balanced')
        for slot,row in enumerate(batch):
            if row['step'] != step or row['slot'] != slot or row['method_group'] != group_of(row):
                raise ValueError('method training schedule position/group differs')
            counts[row['condition']] += 1
            schedule.append([step,slot,row['family_id'],row['query_id'],row['condition'],row['target']])
    if counts != Counter({'B0':800,'N0':400,'N1':3600}):raise ValueError('registered exposure differs')
    if (digest(schedule) != contract['matched_schedule_sha256']
            or run.get('world_query_sequence_sha256') != contract['matched_schedule_sha256']):
        raise ValueError('method schedule hash differs')
    return {'presentations':4800,'optimizer_opportunities':600,'condition_counts':dict(counts),
            'group_counts':{g:1200 for g in GROUPS},'schedule_sha256':digest(schedule)}
