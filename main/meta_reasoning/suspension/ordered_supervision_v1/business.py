"""Synthetic approval rendering. Public sources supply vocabulary only."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re

MASTER_SEED = 20261205
RULES = ('0100', '1000')
ROLES = ('affected', 'residual', 'stable_true', 'stable_false')
VOCABULARY_SOURCES = [
    {'id': 'harvard-roppa', 'title': 'Responsibilities of Purchasers, Preparers and Approvers',
     'url': 'https://policies.fad.harvard.edu/responsibilities-purchasers-preparers-and-approvers',
     'accessed_UTC_date': '2026-12-05', 'document_revision_shown': '2021-03-01',
     'source_type': 'official university policy',
     'grounding_summary': 'Uses purchaser, preparer, approver, business purpose, supporting documentation, budget review and approval-chain vocabulary.',
     'used_for': 'domain vocabulary only; not an executable rule or institutional change claim',
     'verbatim_quote_words': 0},
    {'id': 'bu-procurement-service', 'title': 'BUworks Procurement',
     'url': 'https://www.bu.edu/tech/services/admin/fin-hr-proc/procurement/',
     'accessed_UTC_date': '2026-12-05', 'document_revision_shown': None,
     'source_type': 'official university service documentation',
     'grounding_summary': 'Describes requisitions, purchase orders, suppliers, invoices and budget commitments across a procurement workflow.',
     'used_for': 'domain vocabulary only; not an executable rule or institutional change claim',
     'verbatim_quote_words': 0},
]

EVIDENCE_NAMES = (
    'supplier registration confirmation', 'budget holder sign-off',
    'business-purpose statement', 'supplier quotation record',
    'contract review note', 'delivery requirements note',
    'cost-center validation record', 'duplicate-order review note',
    'requester justification memo', 'funding-source confirmation',
    'purchase-category assessment', 'authorized-approver record',
    'invoice reference check', 'service specification record',
)
REVIEW_NAMES = (
    'supplier readiness', 'funding readiness', 'purchase method',
    'contract readiness', 'request completeness', 'order preparation',
    'invoice readiness', 'release authorization', 'supporting records',
    'exception handling', 'department sign-off', 'procurement routing',
    'fulfilment readiness', 'administrative checks',
)
ITEMS = ('a software subscription', 'a maintenance service', 'office equipment',
         'a translation service', 'workshop materials', 'a data-storage service',
         'a consulting engagement', 'laboratory supplies')
TEAMS = ('operations team', 'research-support team', 'training team', 'facilities team',
         'information-services team', 'administrative team')

FOUNDATION = (
    'This is a synthetic exercise about a fictional purchasing office. The named '
    'organizations in the provenance are vocabulary sources, not the owners of this policy. '
    'Decide only from the policy and records supplied here.\n'
    'A record is valid when it is on file and has not been withdrawn for the same scope '
    'and revision. A missing record is invalid. A withdrawal affects only its named record '
    'with the matching scope and revision. A cleared review can be used as an item in a '
    'later review packet. Recompute dependent reviews when a rule changes. Packet listings '
    'do not by themselves mean AND or OR; the two policy clauses below determine that. '
    'Do not infer additional real-world procurement requirements.'
)

LEARNED_FOUNDATION = (
    'Decide whether the queried review is cleared using your learned review procedure. '
    'This is a synthetic business-approval exercise.\n'
    'A record is valid when it is on file and has not been withdrawn for the same scope '
    'and revision. A missing record is invalid. A withdrawal affects only its named record '
    'with the matching scope and revision. A cleared review can be used as an item in a '
    'later review packet. Packet listings do not by themselves mean AND or OR. '
    'If an update is supplied, it takes priority over earlier rules. Keep every unmentioned '
    'part of the procedure unchanged. Do not infer additional real-world procurement requirements.'
)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def policy(rule):
    if rule not in ('0000', '0100', '1000', '1100'):
        raise ValueError('unregistered two-layer rule')
    group = 'at least one listed item is valid' if rule[0] == '1' else 'every listed item is valid'
    result = 'every listed packet is accepted' if rule[1] == '1' else 'at least one listed packet is accepted'
    return {
        'rule_code': rule,
        'packet_quantifier': 'ANY' if rule[0] == '1' else 'ALL',
        'review_quantifier': 'ALL' if rule[1] == '1' else 'ANY',
        'packet_clause': 'An evidence packet is accepted if and only if '+group+'.',
        'review_clause': 'A review is cleared if and only if '+result+'.',
    }


def changed_rule(rule):
    return str(1-int(rule[0]))+rule[1:]


def overexpanded_rule(rule):
    return str(1-int(rule[0]))+str(1-int(rule[1]))+rule[2:]


def oracle(state, rule):
    """Independent recursive threshold evaluator, including every packet label."""
    config = policy(rule)
    facts = {r['id']: r for r in state['facts']}
    results = {r['id']: r for r in state['results']}
    if len(facts)+len(results) != len(state['facts'])+len(state['results']) or set(facts)&set(results):
        raise ValueError('duplicate nodes')
    cache, packets, visiting = {}, {}, set()

    def value(node):
        if node in cache:
            return cache[node]
        if node in visiting:
            raise ValueError('cyclic dependency')
        visiting.add(node)
        if node in facts:
            fact = facts[node]
            revoked = any((e['target'], e['scope'], e['version']) ==
                          (node, fact['scope'], fact['version']) for e in state['events'])
            outcome = int(fact['active'] and not revoked)
        elif node in results:
            groups = results[node]['groups']
            if not groups or any(not group for group in groups):
                raise ValueError('empty packet or review')
            labels = []
            for group in groups:
                threshold = 1 if config['packet_quantifier'] == 'ANY' else len(group)
                labels.append(int(sum(value(member) for member in group) >= threshold))
            packets[node] = labels
            threshold = len(labels) if config['review_quantifier'] == 'ALL' else 1
            outcome = int(sum(labels) >= threshold)
        else:
            raise ValueError('dangling node: '+node)
        visiting.remove(node)
        cache[node] = outcome
        return outcome

    for node in list(facts)+list(results):
        value(node)
    return {'node_values': cache, 'packet_values': packets}


def surface(family):
    rng = random.Random(int(digest([MASTER_SEED, 'business-surface', family['structure_fingerprint']]), 16))
    facts, reviews = list(EVIDENCE_NAMES), list(REVIEW_NAMES)
    rng.shuffle(facts)
    rng.shuffle(reviews)
    state = family['state']
    if len(state['facts']) > len(facts) or len(state['results']) > len(reviews):
        raise ValueError('fixed vocabulary too small; do not silently reuse names')
    names = {f['id']: facts[i] for i, f in enumerate(sorted(state['facts'], key=lambda r:r['id']))}
    names.update({r['id']: reviews[i]+' review' for i, r in enumerate(sorted(state['results'], key=lambda r:r['id']))})
    scene = {'organization': 'a fictional purchasing office', 'purchase': rng.choice(ITEMS),
             'requesting_team': rng.choice(TEAMS), 'language': 'English'}
    return names, scene


def render_snapshot(state, names):
    lines = []
    for fact in state['facts']:
        status = 'on file' if fact['active'] else 'missing'
        lines.append(f"The record '{names[fact['id']]}' is {status} for scope {fact['scope']} at revision {fact['version']}.")
    for event in state['events']:
        lines.append(f"The office has withdrawn '{names[event['target']]}' for scope {event['scope']} at revision {event['version']}.")
    for result in state['results']:
        for index, members in enumerate(result['groups'], 1):
            items = ', '.join("'"+names[node]+"'" for node in members)
            lines.append(f"In the '{names[result['id']]}', packet {index} lists {items}.")
    return '\n'.join(lines)


def parse_snapshot(text, names, queries):
    """Round-trip the natural-language snapshot without reading source edges."""
    inverse = {value:key for key,value in names.items()}
    if len(inverse) != len(names):
        raise ValueError('surface names are not unique')
    facts, events, groups = [], [], {}
    for line in text.splitlines():
        fact = re.fullmatch(r"The record '([^']+)' is (on file|missing) for scope (\S+) at revision (\d+)\.", line)
        event = re.fullmatch(r"The office has withdrawn '([^']+)' for scope (\S+) at revision (\d+)\.", line)
        packet = re.fullmatch(r"In the '([^']+)', packet (\d+) lists (.+)\.", line)
        if fact:
            name, status, scope, revision = fact.groups()
            facts.append({'id':inverse[name], 'active':status=='on file', 'scope':scope, 'version':int(revision)})
        elif event:
            name, scope, revision = event.groups()
            events.append({'target':inverse[name], 'scope':scope, 'version':int(revision)})
        elif packet:
            name, number, members = packet.groups()
            labels = re.findall(r"'([^']+)'", members)
            if ', '.join("'"+x+"'" for x in labels) != members:
                raise ValueError('ambiguous packet listing')
            node = inverse[name]
            bucket = groups.setdefault(node, {})
            if int(number) in bucket:
                raise ValueError('duplicate packet index')
            bucket[int(number)] = [inverse[x] for x in labels]
        else:
            raise ValueError('unparsed snapshot sentence: '+line)
    results = []
    for node, bucket in groups.items():
        if sorted(bucket) != list(range(1,len(bucket)+1)):
            raise ValueError('noncontiguous packet numbering')
        results.append({'id':node, 'groups':[bucket[i] for i in range(1,len(bucket)+1)]})
    return {'facts':facts, 'events':events, 'results':results, 'queries':list(queries)}


def prompt(scene, snapshot, query_name, old, new=None, full_new=False):
    chosen = new if full_new else old
    lines = [FOUNDATION,
        f"The office is considering {scene['purchase']} requested by its {scene['requesting_team']}.",
        'Policy currently in force:' if full_new else 'Original policy:',
        chosen['packet_clause'], chosen['review_clause']]
    if new is not None and not full_new:
        lines.extend(['Update notice: Replace only the evidence-packet clause with the following sentence.',
                      new['packet_clause'], 'Keep the review-clearance clause and all record rules unchanged.'])
    lines.extend(['Office records and review packets:', snapshot,
        f"Question: Under the policy currently in force, is the '{query_name}' cleared?",
        'Report the validity of each packet listed for that review, in its stated order, and then the final review decision.',
        'Return JSON only: {"packets": [true or false, ...], "final": true or false}.'])
    return '\n'.join(lines)


def _render_source_row(row, family, purpose, answer_format='final_binary'):
    """Preserve the original condition and label; return a new row, never mutate.

    B0 contains no learned aggregation clause. N0/N1 use identical notice wording
    except for the packet quantifier, and neither reveals the result-layer rule.
    FNEW provides the complete updated rule. Existing schedules must call this
    row-for-row; this API does not invent or select training examples.
    """
    rule = row.get('rule', row.get('old_rule'))
    condition = row.get('condition')
    query = row.get('query_id')
    if rule not in ('0000','0100','1000','1100') or condition not in ('B0','N0','N1','FNEW'):
        raise ValueError('registered source rule and B0/N0/N1/FNEW condition are required')
    if answer_format not in ('final_binary','packets_and_final_json'):
        raise ValueError('unknown answer format')
    if query not in family['state']['queries']:
        raise ValueError('query is not in the source family query pool')
    if 'family_id' in row and row['family_id'] != family['id']:
        raise ValueError('source row and family identities differ')
    if purpose == 'training' and family['split'] != 'train':
        raise ValueError('training renderer only accepts source training roots')
    names, scene = surface(family)
    snapshot = render_snapshot(family['state'],names)
    if parse_snapshot(snapshot,names,family['state']['queries']) != family['state']:
        raise ValueError('natural-language snapshot differs from source graph')
    active_rule = changed_rule(rule) if condition in ('N1','FNEW') else rule
    old_values, new_values = oracle(family['state'],rule),oracle(family['state'],changed_rule(rule))
    active = new_values if condition in ('N1','FNEW') else old_values
    target = active['node_values'][query]
    if 'target' in row and row['target'] != target:
        raise ValueError('source target differs from preserved rule semantics')
    lines = [LEARNED_FOUNDATION,
        f"The office is considering {scene['purchase']} requested by its {scene['requesting_team']}."]
    if condition in ('N0','N1'):
        clause = policy(active_rule)['packet_clause']
        lines.append('For this decision, replace the evidence-packet clause with: '+clause+
                     ' Keep every unmentioned part unchanged.')
    elif condition == 'FNEW':
        complete = policy(active_rule)
        lines.append('For this decision, use this complete procedure: '+complete['packet_clause']+' '+complete['review_clause'])
    lines.extend(['Office records and review packets:',snapshot,
        f"Question: Under the policy currently in force, is the '{names[query]}' cleared?"])
    packets=[bool(v) for v in active['packet_values'][query]]
    if answer_format=='final_binary':
        lines.extend(['Your final answer must be exactly false or true.','Answer:'])
        gold_text='true' if target else 'false'
    else:
        lines.extend(['Report the validity of each packet listed for that review, in its stated order, and then the final review decision.',
            'Return JSON only: {"packets": [true or false, ...], "final": true or false}.'])
        gold_text=json.dumps({'packets':packets,'final':bool(target)},separators=(',',':'))
    text='\n'.join(lines)
    result=deepcopy(row)
    result.update(prompt=text,prompt_sha256=digest(text),target=target,
        old_target=old_values['node_values'][query],new_target=new_values['node_values'][query],
        gold_packets=packets,gold_output_text=gold_text,
        natural_language={
            'renderer':'business-source-condition-v1','information_regime':'learned_rule_'+condition,
            'condition_preserved':True,'aggregation_rule_code_for_evaluator_only':active_rule,
            'result_layer_clause_explicit':condition=='FNEW',
            'structural_root_id':family['structure_fingerprint'],
            'source_family_id':family['id'],'source_split':family['split'],
            'source_prompt_sha256':row.get('prompt_sha256',digest(row['prompt']) if 'prompt' in row else None),
            'synthetic':True,'domain_grounding':'vocabulary only',
            'actual_institutional_change':False,'human_semantic_validation':'pending',
            'prior_graph_exposure':'reused project structural root; do not claim unseen',
            'purpose':purpose,'answer_format':answer_format,'schedule_selection_changed':False,
            'packet_gold_is_not_an_observed_model_readout':True})
    return result


def render_training_row(row, family, *, answer_format='final_binary'):
    """Copy/rewrite one existing training row; preserve its target and condition."""
    return _render_source_row(row,family,'training',answer_format)


def render_eval_row(row, family, *, answer_format='final_binary'):
    """Copy/rewrite one evaluation row, including paired packet and final gold."""
    return _render_source_row(row,family,'evaluation',answer_format)
