"""Fixed-registration Boolean endpoints shared by every robustness experiment.

Predictions must already be decoded into semantic Booleans. Labels, token IDs,
and generated strings are never interpreted here. Rates are fractions in [0,1].
Missing/invalid outputs remain in primary denominators. Each registered role
has one query per family and, when notice conditions are present, both N0/N1.
FNEW-only panels are supported and never enter notice-pair endpoints.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json


ROLES = ('affected', 'stable_true', 'stable_false', 'residual')
CONDITIONS = ('N0', 'N1', 'FNEW')
STATES = ('valid', 'invalid', 'truncated', 'failed', 'not_run')
GROUP_FIELDS = (
    'experiment_id', 'model_id', 'model', 'training_method', 'run_id', 'arm',
    'recipe', 'seed', 'checkpoint', 'dose', 'variant', 'label_encoding',
    'readout', 'mode', 'panel', 'split', 'rule', 'dataset', 'policy_variant',
)
IDENTITY_FIELDS = GROUP_FIELDS + (
    'family_id', 'root_id', 'query_id', 'role', 'condition', 'prompt_sha256',
    'input_id', 'old_target', 'new_target', 'boolean_target',
)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def _boolean(value, where, allow_none=False):
    if value is None and allow_none:
        return None
    if type(value) is bool or (type(value) is int and value in (0, 1)):
        return bool(value)
    raise ValueError(f'{where} must be a decoded Boolean or integer 0/1')


def _identity(row, where):
    identity = row.get('id', row.get('request_id'))
    if not isinstance(identity, str) or not identity:
        raise ValueError(f'{where} needs a nonempty id/request_id')
    if 'id' in row and 'request_id' in row and row['id'] != row['request_id']:
        raise ValueError(f'{where} id and request_id disagree')
    return identity


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _record_state(record, request, identity):
    if record is None:
        return {'state': 'not_run', 'prediction': None, 'correct': False,
                'record_present': False}
    for key in IDENTITY_FIELDS:
        if key in record and key in request:
            if key in ('old_target', 'new_target', 'boolean_target'):
                equal = _boolean(record[key], key) == _boolean(request[key], key)
            else:
                equal = _canonical(record[key]) == _canonical(request[key])
            if not equal:
                raise ValueError(f'record metadata mismatch for {identity}: {key}')
    if 'target' in record and _boolean(record['target'], 'record target') != request['_target']:
        raise ValueError(f'record target mismatch for {identity}')
    prediction = _boolean(record.get('decoded_prediction', record.get('prediction')),
                          'record prediction', allow_none=True)
    if 'decoded_prediction' in record and 'prediction' in record:
        if _boolean(record['prediction'], 'prediction', allow_none=True) != prediction:
            raise ValueError(f'decoded_prediction and prediction disagree for {identity}')
    status = record.get('status', 'complete')
    aliases = {'complete': 'valid', 'completed': 'valid', 'ok': 'valid',
               'valid': 'valid', 'invalid': 'invalid', 'truncated': 'truncated',
               'failed': 'failed', 'error': 'failed', 'not_run': 'not_run',
               'length': 'truncated', 'deadline': 'truncated',
               'malformed': 'invalid', 'missing_final': 'invalid'}
    if status not in aliases:
        raise ValueError(f'unrecognized record status for {identity}: {status!r}')
    state = aliases[status]
    reason = record.get('finish_reason')
    if reason in ('length', 'max_tokens', 'deadline') and state not in ('failed', 'not_run'):
        state = 'truncated'
    elif reason in ('error', 'failed') and state != 'not_run':
        state = 'failed'
    elif reason == 'missing_stop' and state == 'valid':
        state = 'invalid'
    if state == 'not_run' and prediction is not None:
        raise ValueError(f'not_run record has a prediction for {identity}')
    for key in ('valid', 'format_valid'):
        if key in record and type(record[key]) is not bool:
            raise ValueError(f'{key} must be Boolean for {identity}')
        if record.get(key) is False and state == 'valid':
            state = 'invalid'
    if prediction is None and state == 'valid':
        state = 'invalid'
    return {'state': state, 'prediction': prediction,
            'correct': state == 'valid' and prediction == request['_target'],
            'record_present': True}


def _prepare(requests, records, group_fields=None):
    requests, records = list(requests), list(records)
    if not requests:
        raise ValueError('nonempty fixed registration required')
    fields = tuple(GROUP_FIELDS if group_fields is None else group_fields)
    if len(set(fields)) != len(fields) or any(not isinstance(k, str) for k in fields):
        raise ValueError('group_fields must contain distinct field names')
    if set(fields) & {'id', 'request_id', 'family_id', 'root_id', 'query_id', 'role', 'condition', 'target'}:
        raise ValueError('group_fields cannot split a family/role/notice pair')
    indexed, groups, metadata = {}, defaultdict(dict), {}
    for source in requests:
        row = deepcopy(source)
        identity = _identity(row, 'request')
        if identity in indexed:
            raise ValueError(f'duplicate registered id: {identity}')
        row['_target'] = _boolean(row.get('target'), 'request target')
        if 'boolean_target' in row and _boolean(row['boolean_target'], 'boolean_target') != row['_target']:
            raise ValueError(f'registered semantic target mismatch: {identity}')
        family = row.get('family_id')
        root = row.get('root_id', family)
        if not isinstance(family, str) or not family or not isinstance(root, str) or not root:
            raise ValueError('family_id/root_id must be nonempty strings')
        if row.get('role') not in ROLES or row.get('condition') not in CONDITIONS:
            raise ValueError('registered role/condition is unsupported')
        stratum = {key: row[key] for key in fields if key in row}
        stratum_key = _canonical(stratum)
        metadata[stratum_key] = stratum
        family_key = (stratum_key, family)
        cell_key = (row['role'], row['condition'])
        if cell_key in groups[family_key]:
            raise ValueError('duplicate registered family/role/condition cell')
        row.update(_id=identity, _stratum_key=stratum_key, _root_id=root)
        indexed[identity] = row
        groups[family_key][cell_key] = identity
    for cells in groups.values():
        rows = [indexed[identity] for identity in cells.values()]
        if len({r['_root_id'] for r in rows}) != 1:
            raise ValueError('root_id differs within a registered family')
        for role in ROLES:
            subset = [r for r in rows if r['role'] == role]
            queries = {_canonical(r['query_id']) for r in subset if 'query_id' in r}
            if len(queries) > 1:
                raise ValueError('multiple queries for one registered family/role')
            notices = {r['condition'] for r in subset} & {'N0', 'N1'}
            if notices and notices != {'N0', 'N1'}:
                raise ValueError('registered notice role requires both N0 and N1; missing records are allowed, missing registration is not')
    record_map = {}
    for record in records:
        identity = _identity(record, 'record')
        if identity not in indexed:
            raise ValueError(f'unregistered record id: {identity}')
        if identity in record_map:
            raise ValueError(f'duplicate record id: {identity}')
        record_map[identity] = record
    outcomes = {identity: _record_state(record_map.get(identity), row, identity)
                for identity, row in indexed.items()}
    return {'requests': indexed, 'outcomes': outcomes, 'groups': groups,
            'metadata': metadata, 'group_fields': fields}


def _units(prepared):
    """Each endpoint unit contains all predictions required for joint success."""
    metrics = defaultdict(list)
    for (stratum, family), cells in sorted(prepared['groups'].items()):
        root = prepared['requests'][next(iter(cells.values()))]['_root_id']

        def add(name, roles, conditions, unit_role):
            members = [(role, condition) for role in roles for condition in conditions]
            if not all(member in cells for member in members):
                return
            metrics[name].append({'stratum_key': stratum, 'family_id': family,
                                  'root_id': root, 'unit_role': unit_role,
                                  'ids': [cells[member] for member in members]})

        names = {'affected': 'Affected', 'stable_true': 'Stable_true',
                 'stable_false': 'Stable_false', 'residual': 'Residual'}
        for role in ROLES:
            add(names[role], [role], ['N0', 'N1'], role)
            add('FNEW/'+names[role], [role], ['FNEW'], role)
            add('FNEW/Overall', [role], ['FNEW'], role)
            if role.startswith('stable_'):
                add('Stable', [role], ['N0', 'N1'], role)
                add('FNEW/Stable', [role], ['FNEW'], role)
            if role == 'affected':
                add('N1_Repair', [role], ['N1'], role)
            else:
                add('N1_Retention', [role], ['N1'], role)
                add('N1_'+names[role]+'_Retention', [role], ['N1'], role)
                if role.startswith('stable_'):
                    add('N1_Stable_Retention', [role], ['N1'], role)
        add('Both-Correct', ['affected', 'residual'], ['N0', 'N1'], 'affected_and_residual')
    return metrics


METRIC_NAMES = (
    'Affected', 'Stable_true', 'Stable_false', 'Stable', 'Residual', 'Both-Correct',
    'N1_Repair', 'N1_Stable_true_Retention', 'N1_Stable_false_Retention',
    'N1_Stable_Retention', 'N1_Residual_Retention', 'N1_Retention',
)
FNEW_NAMES = ('Overall', 'Affected', 'Stable_true', 'Stable_false', 'Stable', 'Residual')


def _unit_result(unit, outcomes):
    rows = [outcomes[identity] for identity in unit['ids']]
    states = {row['state'] for row in rows}
    state = next(state for state in reversed(STATES) if state in states)
    return {'correct': all(row['correct'] for row in rows),
            'valid': state == 'valid', 'state': state,
            'attempted': 'not_run' not in states,
            'output_returned': not (states & {'not_run', 'failed'})}


def _aggregate(units, outcomes, unit_description):
    values = [_unit_result(unit, outcomes) for unit in units]
    correct = sum(value['correct'] for value in values)
    valid = sum(value['valid'] for value in values)
    return {'numerator': correct, 'denominator': len(units),
            'rate': _fraction(correct, len(units)), 'denominator_unit': unit_description,
            'valid_conditional_secondary': {'numerator': correct, 'denominator': valid,
                                            'rate': _fraction(correct, valid)},
            'attempted_units': sum(v['attempted'] for v in values),
            'output_returned_units': sum(v['output_returned'] for v in values),
            'unit_status_counts': {state: sum(v['state'] == state for v in values) for state in STATES},
            'family_count': len({u['family_id'] for u in units}),
            'root_count': len({u['root_id'] for u in units}),
            'family_units': len({(u['stratum_key'], u['family_id']) for u in units}),
            'root_units': len({(u['stratum_key'], u['root_id']) for u in units}),
            'required_query_condition_rows': sum(len(u['ids']) for u in units)}


def _description(name):
    if name == 'Both-Correct':
        return 'registered family within stratum; affected AND residual each correct for N0 AND N1'
    if name.startswith('N1_'):
        return 'registered family-role query within stratum; N1 only'
    if name.startswith('FNEW/'):
        return 'registered family-role query within stratum; FNEW only'
    return 'registered family-role within stratum; N0 AND N1 both correct'


def summarize(requests, records, *, group_fields=None):
    """Aggregate one or many registered strata without dropping missing outputs.

    Missing records become not_run. Explicit target/identity conflicts, duplicate
    IDs/cells, unknown statuses, and incomplete N0/N1 registration raise ValueError.
    Stable pools two role-level units per complete four-role family; it does not
    require the two stable queries to be jointly correct. Both-Correct is strictly
    affected+residual, independent of the stable roles.
    """
    prepared = _prepare(requests, records, group_fields)
    units = _units(prepared)
    indexed, outcomes = prepared['requests'], prepared['outcomes']
    state_counts = Counter(row['state'] for row in outcomes.values())
    n = len(indexed)

    def section(stratum=None):
        def get(name):
            selected = [u for u in units[name] if stratum is None or u['stratum_key'] == stratum]
            return _aggregate(selected, outcomes, _description(name))
        return {'metrics': {name: get(name) for name in METRIC_NAMES},
                'FNEW': {name: get('FNEW/'+name) for name in FNEW_NAMES}}

    counts = {'registered_rows': n, 'record_rows': sum(o['record_present'] for o in outcomes.values()),
              'family_count': len({r['family_id'] for r in indexed.values()}),
              'root_count': len({r['_root_id'] for r in indexed.values()}),
              'family_units': len(prepared['groups']),
              'root_units': len({(r['_stratum_key'], r['_root_id']) for r in indexed.values()}),
              'query_units': len({(r['_stratum_key'], r['family_id'], r['role']) for r in indexed.values()}),
              'strata': len(prepared['metadata'])}
    completion = {'registered_rows': n, 'status_counts': {s: state_counts[s] for s in STATES},
                  'attempted_rows': n-state_counts['not_run'],
                  'output_returned_rows': sum(state_counts[s] for s in ('valid', 'invalid', 'truncated')),
                  'valid_rows': state_counts['valid'],
                  'attempted_rate': (n-state_counts['not_run'])/n,
                  'valid_rate': state_counts['valid']/n,
                  'all_registered_attempted': state_counts['not_run'] == 0,
                  'all_registered_valid': state_counts['valid'] == n}
    families = []
    for (stratum, family), cells in sorted(prepared['groups'].items()):
        root = indexed[next(iter(cells.values()))]['_root_id']
        rows = {role: {condition: {'id': cells[role, condition], **outcomes[cells[role, condition]]}
                       for condition in CONDITIONS if (role, condition) in cells}
                for role in ROLES if any((role, c) in cells for c in CONDITIONS)}
        families.append({'stratum': deepcopy(prepared['metadata'][stratum]),
                         'family_id': family, 'root_id': root, 'roles': rows})
    return {'schema': 'robustness-fixed-registration-metrics-v1', 'rates_are_fractions': True,
            'primary_denominator': 'all registered endpoint units; invalid/truncated/failed/not_run count as not correct',
            'group_fields': list(prepared['group_fields']), 'counts': counts, 'completion': completion,
            **section(), 'strata': [{'stratum': deepcopy(prepared['metadata'][key]), **section(key)}
                                    for key in sorted(prepared['metadata'])],
            'family_results': families,
            'interpretation': 'Pooled family-units can repeat roots across models, seeds, rules or variants; they are not independent root counts. No all-roles-joint metric is substituted for Both-Correct.'}


def compare_paired(requests, baseline_records, candidate_records, *,
                   candidate_requests=None, match_fields=None):
    """Fixed-denominator repair/damage transitions on exactly matched semantics.

    By default both records use the same registration/IDs. For different run IDs,
    supply candidate_requests and explicit match_fields excluding the intervention
    (e.g. arm/run_id), while retaining rule/seed/panel/mode as appropriate. Colliding
    or unmatched family/query identities and any target mismatch are rejected.
    Correctness loss from missing/invalid output is included in primary damage;
    only the secondary table conditions on both predictions being valid.
    """
    if candidate_requests is not None and match_fields is None:
        raise ValueError('different registrations require explicit match_fields')
    requests = list(requests)
    baseline = _prepare(requests, baseline_records, match_fields)
    candidate = _prepare(candidate_requests if candidate_requests is not None else requests,
                         candidate_records, match_fields)

    def matched_rows(prepared):
        result = {}
        for identity, row in prepared['requests'].items():
            key = (row['_stratum_key'], row['family_id'], row['role'], row['condition'])
            result[key] = (identity, row)
        return result

    before_rows, after_rows = matched_rows(baseline), matched_rows(candidate)
    if set(before_rows) != set(after_rows):
        raise ValueError('paired registration differs; unmatched families/roles/conditions')
    for key in before_rows:
        _, left = before_rows[key]
        _, right = after_rows[key]
        if (left['_target'] != right['_target'] or left['_root_id'] != right['_root_id']
                or left.get('query_id') != right.get('query_id')):
            raise ValueError('paired semantic target/root/query mismatch')
    before_units, after_units = _units(baseline), _units(candidate)
    compared = {}
    for name in METRIC_NAMES + tuple('FNEW/'+n for n in FNEW_NAMES):
        def keyed(units):
            return {(u['stratum_key'], u['family_id'], u['unit_role']): u for u in units}
        left, right = keyed(before_units[name]), keyed(after_units[name])
        if set(left) != set(right):
            raise ValueError('paired metric unit registration differs')
        pairs = [(_unit_result(left[key], baseline['outcomes']),
                  _unit_result(right[key], candidate['outcomes'])) for key in sorted(left)]

        def transitions(values):
            table = {'wrong_to_correct': 0, 'correct_to_wrong': 0,
                     'correct_to_correct': 0, 'wrong_to_wrong': 0}
            for b, c in values:
                name = ('correct' if b['correct'] else 'wrong')+'_to_'+('correct' if c['correct'] else 'wrong')
                table[name] += 1
            baseline_wrong = table['wrong_to_correct']+table['wrong_to_wrong']
            baseline_correct = table['correct_to_correct']+table['correct_to_wrong']
            return {'denominator': len(values), 'transitions': table,
                    'repair': {'numerator': table['wrong_to_correct'], 'denominator': len(values),
                               'rate': _fraction(table['wrong_to_correct'], len(values))},
                    'damage': {'numerator': table['correct_to_wrong'], 'denominator': len(values),
                               'rate': _fraction(table['correct_to_wrong'], len(values))},
                    'repair_among_baseline_not_correct': {
                        'numerator': table['wrong_to_correct'], 'denominator': baseline_wrong,
                        'rate': _fraction(table['wrong_to_correct'], baseline_wrong)},
                    'damage_among_baseline_correct': {
                        'numerator': table['correct_to_wrong'], 'denominator': baseline_correct,
                        'rate': _fraction(table['correct_to_wrong'], baseline_correct)},
                    'baseline_correct': baseline_correct,
                    'candidate_correct': table['correct_to_correct']+table['wrong_to_correct'],
                    'net_correct_change': table['wrong_to_correct']-table['correct_to_wrong']}

        result = transitions(pairs)
        result['valid_pair_conditional_secondary'] = transitions([(b, c) for b, c in pairs if b['valid'] and c['valid']])
        result['baseline_valid_units'] = sum(b['valid'] for b, _ in pairs)
        result['candidate_valid_units'] = sum(c['valid'] for _, c in pairs)
        compared[name] = result
    return {'schema': 'robustness-paired-repair-damage-v1',
            'primary_denominator': 'all matched registered units; missing/invalid predictions count as not correct',
            'wrong_in_transition_table_means': 'not correct, including invalid/truncated/failed/not_run',
            'metrics': {name: compared[name] for name in METRIC_NAMES},
            'FNEW': {name: compared['FNEW/'+name] for name in FNEW_NAMES}}
