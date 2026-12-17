"""Standalone reproduction driver for the 36 retained adapters. CPU-only by default."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import time

from meta_reasoning.suspension.ordered_supervision_v1 import prepare as prep
from meta_reasoning.suspension.ordered_supervision_v1.contract import CONDITIONS, require
from meta_reasoning.suspension.robustness_expansion_v1.variants import generate_training_roots
from meta_reasoning.suspension.robustness_expansion_v1.engine import write, append

DESIGN = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf8"))


def generate():
    train = []
    for name, count in (("training", 512), ("confirmation", 64)):
        spec = DESIGN[name]
        value = generate_training_roots(train, seed=spec["seed"], count=count,
                                        extra_excluded_fingerprints=spec["excluded_hashes"])
        require(value["generation"]["exclusion_registry_sha256"] == spec["exclusion_registry_sha256"],
                "historical exclusion sets differ")
        rows = value["families"]
        if name == "training":
            train = rows
        else:
            for i, row in enumerate(rows):
                row.update(id=f'ordered-confirm-{i:03d}', split='new_ordered_confirmation')
                row['exposure'] = {'prior_model_evaluation': False, 'used_for_training': False,
                                   'selection': 'fixed stream and structural exclusions, dual Boolean oracles only'}
        digest = sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        require(digest == spec["sha256"], f"{name} graph mismatch")
    return train, rows


def build(run_id, training, confirmation):
    block, rule, *parts, last = run_id.split('_')
    recipe, seed = '_'.join(parts), int(last.removeprefix('seed'))
    families = {f['id']: f for f in training}
    schedule = prep.common_schedule(training, rule, seed, not recipe.endswith('noB'))
    batches = []
    for batch in schedule:
        rendered = []
        for item in batch:
            row = deepcopy(item)
            row.update(run_id=run_id, recipe=recipe, sample_id=f'train:{run_id}:{row["step"]}:{row["slot"]}')
            rendered.append(prep.surface_row(row, families[row['family_id']], block, recipe))
        batches.append(rendered)
    formal = confirmation[:20] if block == 'business' else confirmation
    queries = []
    for panel, graphs in [('main', formal), ('truth_table', prep.truth_table())]:
        for graph in graphs:
            for condition in CONDITIONS:
                for query in graph['panels'][rule[0]]['queries']:
                    row = prep.make_row(graph, query, rule, condition, run_id, recipe, seed, panel=panel)
                    queries.append(prep.surface_row(row, graph, block, recipe))
    run = {'run_id': run_id, 'rule': rule, 'recipe': recipe, 'seed': seed, 'initialization_seed': seed,
           'batches': batches, 'label_encoding': {'name': 'native', 'boolean_to_answer': {'0': 'false', '1': 'true'}}}
    package = {'schema': 'ordered-supervision-material-v1', 'run': run, 'block': block, 'model_key': 'qwen',
               'backend_config': DESIGN['backend'], 'evaluation_requests': queries,
               'loss': 'mean_tokens_within_response_then_mean4_questions', 'updates': 600,
               'balance_resampling_changes': [], 'inference_input_fields': ['prompt'], 'private_gold_never_rendered': True,
               'evaluation': {'primary': 'unrestricted_greedy_complete_response', 'max_new_tokens': 64,
                              'batch_size_candidate': 4, 'batch_size_requires_engineering': True}}
    prep.validate(package)
    raw = (json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    require(sha256(raw).hexdigest() == DESIGN["runs"][run_id], f"{run_id} material SHA-256 mismatch")
    return package


def fit(package, out, hours):
    """Use one already available dedicated GPU. This driver has no scheduler integration."""
    from meta_reasoning.suspension.ordered_supervision_v1.backend import OrderedBackend, engineering
    from meta_reasoning.suspension.ordered_supervision_v1.eval import evaluate
    from meta_reasoning.suspension.ordered_supervision_v1.tokens import audit
    run = package['run']
    run_id = run['run_id']
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + hours * 3600
    wrapper = OrderedBackend(package['backend_config'])
    write(out/'tokens.json', audit(package, wrapper.backend.tokenizer))
    receipt = engineering(package, wrapper, out, deadline)
    init = wrapper.start_run(run)
    require(init['fingerprint'] == receipt['initial_fingerprint'], 'adapter reset failed')
    initial = wrapper.save(out/'initial.pt')
    state = {'run_id': run_id, 'status': 'training', 'completed_evaluations': 0}
    for step, rows in enumerate(run['batches'], 1):
        require(time.monotonic() + 120 < deadline, 'training time limit')
        logs = wrapper.train_batch(rows, step=step)
        append(out/'training.jsonl', {'run_id': run_id, 'step': step, **logs})
        state['completed_training_steps'] = step
    final = wrapper.save(out/'final.pt')
    require(final['fingerprint'] != initial['fingerprint'] and wrapper.base_unchanged(), 'learning guard failed')
    final.update(completed_steps=600, actual_optimizer_updates=600, initial_fingerprint=initial['fingerprint'],
                 source_material_sha256=DESIGN['runs'][run_id])
    write(out/'final_checkpoint.json', final)
    state['status'] = 'evaluating'
    evaluate(package, wrapper, out, final, deadline, state)
    state['status'] = 'complete'
    write(out/'run_status.json', state)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['list', 'graphs', 'check', 'train'])
    p.add_argument('--run', choices=DESIGN['runs'])
    p.add_argument('--out', type=Path, help='new directory for one run or graph export')
    p.add_argument('--hours', type=float, default=6.0, help='per-run time budget in hours')
    args = p.parse_args()
    if args.action == 'list':
        print(*DESIGN['runs'], sep='\n')
        return
    if args.action == 'train' and not (args.run and args.out and 0 < args.hours <= 72):
        p.error('train requires --run, a fresh --out and a finite budget of at most 72 hours')
    train, confirmation = generate()
    if args.action == 'graphs':
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            write(args.out/'training.json', train)
            write(args.out/'confirmation.json', confirmation)
        print('PASS 512 training graphs and 64 confirmation graphs')
        return
    if args.action == 'train':
        fit(build(args.run, train, confirmation), args.out, args.hours)
        return
    for run_id in ([args.run] if args.run else DESIGN['runs']):
        package = build(run_id, train, confirmation)
        print('PASS', run_id, '2400 training rows,', len(package['evaluation_requests']), 'queries', flush=True)


if __name__ == '__main__':
    main()
