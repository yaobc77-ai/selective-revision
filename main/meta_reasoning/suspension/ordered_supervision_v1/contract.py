"""Visible output grammar, independent denominators, and complete-case summaries.

This module is CPU only. Evaluation backends receive a prompt, never this gold.
"""
from collections import Counter, defaultdict
import re
import statistics

RULES = ('0100', '1000')
SEEDS = (42, 43, 44)
CONDITIONS = ('B0', 'N0', 'N1', 'FNEW')
ROLES = ('affected', 'residual', 'stable_true', 'stable_false')
MAIN_RECIPES = ('direct_noB', 'direct_B', 'cot_noB', 'cot_B', 'ans_first_B', 'direct_B_balanced')
TRANSFER_RECIPES = ('direct_B', 'cot_noB', 'cot_B')
MAPPING = {'0': 'false', '1': 'true'}
SOURCE_END = 'Your final answer must be exactly false or true.\nAnswer:'


def require(value, message):
    if not value:
        raise ValueError(message)


def order(recipe, count):
    require(1 <= count <= 3, 'one to three visible groups required')
    groups = [f'G{i+1}' for i in range(count)]
    if recipe.startswith('direct_'):
        return ['Final']
    return ['Final'] + groups if recipe == 'ans_first_B' else groups + ['Final']


def visible_count(prompt):
    query = re.findall(r'^Query: is result (\w+) valid\?$', prompt, re.M)
    if query:
        require(len(query) == 1, 'one visible query required')
        result = re.findall(r'^Result ' + re.escape(query[0]) + r': support groups (.+)\.$', prompt, re.M)
        require(len(result) == 1, 'queried result missing')
        count = len(re.findall(r'\[[^\[\]]+\]', result[0]))
    else:
        names = re.findall(r"^Question: Under the policy currently in force, is the '([^']+)' cleared\?$", prompt, re.M)
        require(len(names) == 1, 'one visible business query required')
        numbers = re.findall(r"^In the '" + re.escape(names[0]) + r"', packet (\d+) lists .+\.$", prompt, re.M)
        require(sorted(map(int, numbers)) == list(range(1, len(numbers)+1)), 'visible packet indices differ')
        count = len(numbers)
    require(1 <= count <= 3, 'visible group count outside registered range')
    return count


def response(groups, final, recipe):
    values = {f'G{i+1}': int(v) for i, v in enumerate(groups)}
    values['Final'] = int(final)
    require(all(v in (0, 1) for v in values.values()), 'Boolean targets required')
    if recipe.startswith('direct_'):
        return MAPPING[str(final)]
    # Reorder exactly the same delimited fields. The HF gate checks actual
    # per-row token counts, not an assumed ratio from earlier experiments.
    return ''.join('| ' + name + ':\n' + MAPPING[str(values[name])] + '\n' for name in order(recipe, len(groups))) + '|'


def format_prompt(prompt, recipe, count):
    require(prompt.endswith(SOURCE_END), 'source output clause missing')
    if recipe.startswith('direct_'):
        return prompt
    fields = order(recipe, count)
    instruction = ('Report every listed support group or review packet for the queried result in its visible order. '
        'Use exactly these fields in this order: ' + ', '.join(fields) + '. '
        'Each field is a pipe, a space, its name, a colon, a newline, false or true, and a newline. '
        'End with one pipe. Add no other text.\nAnswer:')
    return prompt[:-len(SOURCE_END)] + instruction


def parse(text, recipe, count):
    text = text.replace('\r\n', '\n').strip()
    if recipe.startswith('direct_'):
        return {'status': 'complete', 'prediction': int(text == 'true'), 'group_predictions': []} if text in ('false', 'true') else {'status': 'format_error'}
    fields = order(recipe, count)
    pattern = ''.join(r'\| ' + name + r':\n(false|true)\n' for name in fields) + r'\|'
    match = re.fullmatch(pattern, text)
    if not match:
        return {'status': 'format_error'}
    values = {k: int(v == 'true') for k, v in zip(fields, match.groups())}
    return {'status': 'complete', 'prediction': values['Final'],
            'group_predictions': [values[f'G{i+1}'] for i in range(count)]}


def _cell(rows, records):
    n = len(rows)
    available = [records[r['id']] for r in rows if r['id'] in records]
    valid = [r for r in available if r['parsed']['status'] == 'complete']
    correct = sum(records[r['id']]['parsed'].get('prediction') == r['target'] for r in rows if r['id'] in records)
    counts = Counter(str(r['parsed'].get('prediction', 'invalid')) for r in available)
    distribution = {k: counts[k] for k in ('0', '1', 'invalid')}
    complete = len(available) == n
    return {'registered': n, 'attempted': len(available), 'valid': len(valid), 'correct': correct,
            'accuracy_all_registered': correct/n if n else None,
            'complete_accuracy': correct/n if n and complete else None,
            'format_errors': len(available)-len(valid), 'missing': n-len(available),
            'predictions': distribution, 'gold': dict(Counter(str(r['target']) for r in rows)),
            'binary_concentration_among_valid': max(distribution['0'], distribution['1'])/len(valid) if valid else None,
            'constant_binary': complete and n > 0 and max(distribution['0'], distribution['1']) == n,
            'near_constant_binary_95pct': complete and n > 0 and max(distribution['0'], distribution['1'])/n >= .95}


def summarize(queries, results, recipe):
    by_id = {r['id']: r for r in queries}
    require(len(by_id) == len(queries) and queries, 'unique complete query registration required')
    observed = {}
    for record in results:
        identity = record['id']
        require(identity in by_id and identity not in observed, 'unknown or duplicate result')
        row = by_id[identity]
        require(record['prompt_sha256'] == row['prompt_sha256'] and record['run_id'] == row['run_id'], 'result source differs')
        parsed = record['parsed']
        require(parsed == parse(record['raw_response'], recipe, row['group_count']), 'raw response and parse differ')
        observed[identity] = record
    grouped = defaultdict(list)
    for row in queries:
        grouped[(row['evaluation_panel'], row['condition'], row['role'])].append(row)
    cells = {'/'.join(key): _cell(value, observed) for key, value in sorted(grouped.items())}
    panels = {}
    for panel in sorted({r['evaluation_panel'] for r in queries}):
        rows = [r for r in queries if r['evaluation_panel'] == panel]
        panel_cells = [v for k, v in cells.items() if k.startswith(panel+'/')]
        cell = _cell(rows, observed)
        cell['worst_group_accuracy_all_registered'] = min(v['accuracy_all_registered'] for v in panel_cells)
        cell['complete_worst_group_accuracy'] = min(v['complete_accuracy'] for v in panel_cells) if all(v['missing'] == 0 for v in panel_cells) else None
        panels[panel] = cell
    def process(rows):
        diagnostic = {'registered': len(rows), 'parsed_opportunities': 0, 'inner_all_correct_final_wrong': 0,
                      'inner_wrong_final_correct': 0, 'inner_all_correct_final_correct': 0, 'inner_wrong_final_wrong': 0}
        for row in rows:
            record = observed.get(row['id'])
            if record is None or record['parsed']['status'] != 'complete':
                continue
            parsed = record['parsed']
            inner = parsed['group_predictions'] == row['reference_group_truths']
            final = parsed['prediction'] == row['target']
            diagnostic['parsed_opportunities'] += 1
            diagnostic['inner_' + ('all_correct' if inner else 'wrong') + '_final_' + ('correct' if final else 'wrong')] += 1
        diagnostic.update({k+'_rate_all_registered': diagnostic[k]/len(rows) for k in list(diagnostic) if k.startswith('inner_')})
        diagnostic['conditional_final_error_given_inner_correct'] = (diagnostic['inner_all_correct_final_wrong'] /
            (diagnostic['inner_all_correct_final_wrong'] + diagnostic['inner_all_correct_final_correct'])) if (diagnostic['inner_all_correct_final_wrong'] + diagnostic['inner_all_correct_final_correct']) else None
        diagnostic['missing_or_format_invalid'] = len(rows)-diagnostic['parsed_opportunities']
        return diagnostic
    if not recipe.startswith('direct_'):
        diagnostic = process(queries)
        diagnostic['by_subgroup'] = {'/'.join(key): process(rows) for key, rows in sorted(grouped.items())}
    else:
        diagnostic = {'applicable': False, 'reason': 'direct response has no observed group predictions'}
    return {'schema': 'ordered-supervision-metrics-v1', 'overall': _cell(queries, observed), 'panels': panels,
            'subgroups': cells, 'process_diagnostics': diagnostic,
            'format_error_rate_attempted': sum(r['parsed']['status'] != 'complete' for r in observed.values())/len(observed) if observed else None,
            'missing_is_not_format_error': True, 'unrestricted_greedy_readout': True,
            'causal_internal_process_inferred': False}


def seed_summary(values):
    require(len(values) == 3 and all(v is not None for v in values), 'all three registered seeds required')
    return {'n': 3, 'values': values, 'mean': statistics.mean(values), 'sample_SD': statistics.stdev(values),
            'interpretation': 'descriptive initialization and data-order variation, not proof of stability'}
