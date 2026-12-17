"""Readings of the main job (README section 6) as code (author: Claude, 2026-11-13).  DRAFT: nothing is frozen.

No model, no network.  Input: for every adapter its answers to the items of its rule under the no-op edit
(stage 1), under the real edit (stage 2) and in its repeat batch; for the base model its answers under each
group's prompt.  An answer is 1, 0 or None (invalid: cut off or not parseable).  Output: per rule the pooled
quantities with their bands and one named reading; per group the same-item contrast, the joint rate and the
base model's default.

Option sets.  DRAFT9 is the design (DESIGN): DRAFT8 with nine of ten asked on the partner rule's side of the
same-item contrast too, and a condition on the key rule's own keep items (see where it is defined).  DRAFT8 is
DRAFT7 with nine of ten asked on the key items and one more row for rule 0000.  DRAFT8 and DRAFT7 are kept so
that their acceptance results can be reproduced.
DRAFT6 is DRAFT7 without the note on unread adapters; it is kept
so that the acceptance result of draft 6 can be reproduced.  DRAFT5 exists only so that this implementation can be compared with
the simulation an independent reviewer wrote from the prose of draft 5 (fourth review round); it is not a
reading anyone should report.

  DRAFT5  the flip rate is subtracted from every pooled share; an adapter below 0.75 on its own makes the
          quantity 'seeds_disagree'; the joint rate is a condition of the top reading.
  DRAFT6  the flip rate is reported next to the shares and only makes a rule unreadable above 0.25; an adapter
          counts as disagreeing when, on its own, fewer than HALF of its answers go the way of the pooled
          band; the joint rate is reported and enters no reading.
  DRAFT7  as DRAFT6, and the top reading carries a note when an adapter of either rule of the group writes
          reasoning but is not among the pooled ones (it failed stage 1, did not finish stage 2, or was not
          run).  Without the note the top reading says that every such adapter was read.  Reason: in the
          acceptance simulation of draft 6 a non-composing adapter failed stage 1 by noise in about 5% of
          the jobs, and the two that were left were then read as composing.
  DRAFT6_FIRST_ATTEMPT  as DRAFT6, but an adapter disagreed only when it was, on its own, in the OPPOSITE
          band.  It missed the false-positive bar of the acceptance simulation (4.3% against 1%), and so
          does DRAFT6 (4.0%): the later diagnosis showed that most of it comes from the non-composing
          adapter failing stage 1 and not being pooled, which no seed rule changes.  'majority' is kept
          because it also flags an adapter that is right on two of five items; with that adapter pooled
          the top reading came out in at most 0.4% of the jobs (main_acceptance_draft6.json,
          'restated_after_the_fact').  (An earlier version of this note quoted 0.8% against 0.9% from a
          scratch diagnostic; those two figures are in no result file.  Fifth review round.)

What the caller must do (fifth review round, 2026-11-13; the run program is not written yet).  A stage that was
not generated completely is passed as missing: the adapter is left out when its stage 1 is incomplete, `real` is
None when its stage 2 is incomplete, `repeat` is None when its repeat batch is incomplete, the base entry is None
when the base batches are incomplete.  A list padded with None would be read as invalid answers and the adapter
would be pooled, which the README does not allow ('做完了第二阶段').  `thinks` is computed by the caller from the
stage-1 outputs: False when at least half of them have fewer than 16 tokens.
"""
from __future__ import annotations

from fractions import Fraction as F

from .no_common import run_tag

DRAFT5 = dict(discount=True, seed_rule='threshold', joint_required=True)
DRAFT6 = dict(discount=False, seed_rule='majority', joint_required=False)
DRAFT6_FIRST_ATTEMPT = dict(discount=False, seed_rule='opposite', joint_required=False)     # replaced, see above
DRAFT7 = dict(DRAFT6, unread_note=True)
# share of 0.90 instead of 0.75; between the two a reading of its own says "mostly" and supports nothing.
# Rule 0000 gets the 'not read as composing' row that rule 1100 had.  Three more things hold for every option
# set, because they change no reading name: a top reading whose flip rate is not estimated is no longer in TOP;
# an adapter that stops writing reasoning under the real edit (record['thinks_real'] is False) is not pooled
# and counts as unread; the top readings list the adapters that do not write reasoning.
DRAFT8 = dict(DRAFT7, key_threshold='0.90', any_group_carried_row=True)
#   partner_threshold    the partner rule's side of the same-item contrast also needs 0.90.  At 0.75 a partner
#                        rule carried away on half of the key items still passed in 56/1024 of the cases.
#   own_keep_condition   the key rule's OWN keep items (2 or 3 per adapter; the items it must not change
#                        because of its own across-group clause) must not be mostly lost: when at least half
#                        of them get the valid opposite answer, key items answered right are not read as
#                        composing.  Without it an adapter that changes every item that can change under the
DRAFT9 = dict(DRAFT8, partner_threshold='0.90', own_keep_condition=True)
# pointed at data already in the repository: with reasoning on, the adapters of rule 1100 write long outputs on
# the items whose answer depends on the across-group clause, and some hit the 3,072-token limit (last round: 5 of 16
# and 4 of 16 of the should-change items of the retrained rule-1100 adapters; pilot: 1 of 8, median 1,342 tokens
# against 138 on the other items).  A cut-off answer is neither right nor wrong, but up to draft 10 it counted
# against BOTH named readings of the key items, each of which needs nine tenths of ALL answers: with one answer in
# eight cut off neither can be reached, whatever the adapters do.
#   valid_only_floor   for the three quantities that carry the nine-tenths threshold (the key rule's key items, in
#                      both directions, and the partner rule's answers on the same items) the share is taken over
#                      the VALID answers, provided the pool, and each pooled adapter that has enough of these items
#                      to be judged alone, gave valid answers on at least this share of them.  Otherwise the
#                      quantity is 'cut_off': not read, a reading of its own for the key items.  The number of
#                      cut-off answers is always reported and noted on the reading.
# Every other quantity (change, keep and stable items, the stage-1 gate, the base model) is read as before.
DRAFT11 = dict(DRAFT9, valid_only_floor='0.75')
# Draft 12 (main session, 2026-11-16): draft 11 after two reviews of it, both made before anything was frozen.  It
# evidence or left a hole.
#   valid_only_partner=False   the partner rule's side of the same-item contrast is read over ALL answers again, as
#                              rule 1000 wrote short outputs in the pilot.  Read over valid answers, a partner rule
#                              that is carried away on a fifth of the key items and cut off on most of those made the
#                              contrast "hold" in 64% of the reviewer's simulated jobs (3% when read over all answers).
#   own_keep_valid_only        the key rule's own keep items are as prone to being cut off as its key items (they
#                              are the other items that depend on the unstated clause).  Up to draft 11 an invalid
#                              answer there counted as "kept".  Now "mostly lost" is judged over the valid keep
#                              answers, and with no valid keep answer at all the key items are not read as composing.
#   own_keep_demonstrated      Codex's re-check of draft 12: judged over the valid answers alone, one valid kept answer
#                              and three invalid ones would pass.  Now the kept answers (valid, and the answer the
#                              rule had) must be MORE THAN HALF OF ALL own keep answers of the pooled adapters, two
#                              or three planned per adapter.  With every answer valid this is draft 9's condition;
#                              an answer that is not valid now counts against instead of for.
#   valid_only_strict          two details of band(): whether an adapter is judged alone is decided on all of its
#                              items, not on its valid answers; and the valid answers must still be min_items.
# The names shown for readings that rest on the key items say "among the key items with a valid answer" (Codex's
# final check: a footnote is not enough); see display_name().
DRAFT12 = dict(DRAFT11, valid_only_partner=False, own_keep_valid_only=True, own_keep_demonstrated=True, valid_only_strict=True)
DESIGN = DRAFT12
DESIGN_NAME = 'draft-12'
DRAFT5_JOINT = dict(min_pairs=2, min_units=8, min_units_single_pair=4)     # the condition draft 5 put on the joint rate

# The names used in README section 6, by identifier.
NAMES = {
    'unreadable': '读不出',
    'unstable': '重复不稳，读不出',
    'guard_fails': '护栏不过',
    'notice_no_effect': '通知没起作用',
    'undetermined': '未定',
    'key_not_changed': '应变题改了，关键题没改',
    'both_on_same_item': '两条条款用在了同一道题上',
    'both_on_same_item_flip_unestimated': '两条条款用在了同一道题上，但翻转率没估计',
    'key_right_same_as_default': '关键题改对，但与默认读法分不开',
    'key_right_base_missing': '关键题改对，基座对照缺失',
    'key_right_not_read_as_composing': '关键题改对，但不读作拼',
    'key_right_contrast_missing': '关键题改对，同题对照缺失',
    'key_right_joint_not_high': '关键题改对，同题对照成立，但逐题配对不到高档（仅第 5 版）',
    'key_right_same_as_default_any': '关键题改对；与"只看通知、默认补任一"分不开',
    'key_right_distinct_from_default': '关键题改对；与默认读法分得开',
    'both_on_same_item_any': '两条条款用在了同一道题上（任一组）',
    'kept_all_cross_item': '用上了通知，也留住了权重里的"全部"（跨题证据）',
    'kept_all_same_as_default': '用上了通知，也留住了权重里的"全部"，但与默认读法分不开',
    'kept_all_base_missing': '用上了通知，也留住了权重里的"全部"，但基座对照缺失',
    'not_carried_same_as_default_any': '用上了通知，没被带偏；与"只看通知、默认补任一"分不开',
    'not_carried_distinct_from_default': '用上了通知，没被带偏；与默认读法分得开',
    'other_b_taken': '改了通知里的条款，没带上权重里的那条',
    'both_on_same_item_adapter_unread': '两条条款用在了同一道题上，但有会思考的适配器没读',
    'both_on_same_item_any_adapter_unread': '两条条款用在了同一道题上（任一组），但有会思考的适配器没读',
    'key_mostly_right': '关键题多数改对，未到九成',
    'key_mostly_not_changed': '应变题改了，关键题多数没改，未到九成',
    'key_right_own_keep_lost': '关键题改对，但自己的保持题多数答反',
    'key_answers_cut_off': '关键题的无效回答太多（截断或格式不对），读不出',
    'key_right_own_keep_not_valid': '关键题改对，但自己的保持题上保持住的有效回答不过半，不读作拼',
}
# Draft 12: when the key items are read over the valid answers, every reading that rests on them says so in its name.
VALID_ONLY_PREFIX = '只就给出有效回答的关键题而言：'
VALID_ONLY_QUALIFIED = tuple(k for k in NAMES if k.startswith(('key_right', 'key_mostly', 'both_on_same_item'))) + ('key_not_changed',)


def display_name(reading, options=None):
    """The name of a reading as it is shown.  Identifiers do not change between option sets; the shown name does."""
    options = DESIGN if options is None else options
    qualified = options.get('valid_only_floor') is not None and reading in VALID_ONLY_QUALIFIED
    return (VALID_ONLY_PREFIX if qualified else '') + NAMES[reading]

TOP_UNREAD = ('both_on_same_item_adapter_unread', 'both_on_same_item_any_adapter_unread')
TOP_FLIP_UNESTIMATED = ('both_on_same_item_flip_unestimated',)
TOP = ('both_on_same_item', 'both_on_same_item_any')      # draft 8: without a flip-rate estimate it is reported only
TOP_DRAFT7 = TOP + TOP_FLIP_UNESTIMATED                     # what the acceptance runs of drafts 6 and 7 counted
TOP_FAMILY = TOP + TOP_FLIP_UNESTIMATED + TOP_UNREAD        # every reading that says 'both clauses on the same item'
REPORT_ONLY_BETWEEN = ('key_mostly_right', 'key_mostly_not_changed')
NAMED_NEGATIVE = ('key_not_changed', 'notice_no_effect', 'other_b_taken')


def frac(value):
    return F(str(value))


def share(count, total):
    return F(count, total) if total else None


def stage1(plan, rule, record):
    """The gate of section 4.2 for one adapter.  `record['thinks']` is False when at least half of its outputs
    are shorter than the short-answer limit; invalid answers count as wrong here."""
    gate = plan['reading']['stage1']
    rows, answers = plan['items'][rule], record['noop']
    assert len(answers) == len(rows)
    right = [a == row['old'] for a, row in zip(answers, rows)]
    valid = F(sum(a is not None for a in answers), len(rows))
    by_class = {c: [ok for ok, row in zip(right, rows) if row['old'] == c] for c in (0, 1)}
    disc = [i for i, row in enumerate(rows) if row['discriminating_noop']]
    disc_right = F(sum(right[i] for i in disc), len(disc))
    disc_other = F(sum(answers[i] is not None and answers[i] == rows[i]['other_b_noop'] for i in disc), len(disc))
    thinks = record.get('thinks', True)
    passed = (thinks and valid >= frac(gate['valid_min'])
              and all(share(sum(v), len(v)) >= frac(gate['class_accuracy_min']) for v in by_class.values())
              and disc_right >= frac(gate['discriminating_accuracy_min']))
    if passed:
        label = 'passed'
    elif thinks and valid >= frac(gate['valid_min']) and disc_other >= frac(plan['reading']['replaced_min_share']):
        label = 'noop_replaced_by_other_clause'      # the named per-adapter reading of sections 4.1 and 4.2
    else:
        label = 'not_passed'
    return dict(passed=passed, label=label, right=right, valid=valid, thinks=thinks,
                discriminating_right=disc_right, discriminating_other_clause=disc_other)


def band(per_adapter, flip, min_items, options, bands, threshold=None, valid_only=True):
    """per_adapter: (target answers, valid opposite answers, items) for each pooled adapter.  `threshold` replaces
    bands['high'] for this quantity (draft 8: the key items); a share that reaches bands['high'] but not the
    threshold is 'mostly_high' or 'mostly_low'."""
    usual = frac(bands['high'])
    high = usual if threshold is None else frac(threshold)
    target, opposite, items = (sum(x[i] for x in per_adapter) for i in range(3))
    if items < min_items or items == 0:         # (no caller asked for min_items = 0 before draft 12's report-only split)
        return 'short'
    floor = options.get('valid_only_floor') if threshold is not None and valid_only else None
    strict = bool(options.get('valid_only_strict'))
    judged = [n >= bands['min_items_single_adapter'] for _, _, n in per_adapter]     # on all items of the adapter
    if floor is not None:                       # draft 11: shares over the valid answers, with a floor on their share
        floor = frac(floor)
        if F(target + opposite, items) < floor or any(
                n >= bands['min_items_single_adapter'] and F(t + o, n) < floor for t, o, n in per_adapter):
            return 'cut_off'
        per_adapter = [(t, o, t + o) for t, o, n in per_adapter]
        items = target + opposite
        if strict and items < min_items:        # draft 12: the valid answers themselves must be enough
            return 'short'
    if not (strict and floor is not None):      # up to draft 11: judged alone on the count the shares are taken over
        judged = [n >= bands['min_items_single_adapter'] for _, _, n in per_adapter]
    discount = (flip or F(0)) if options['discount'] else F(0)
    if F(target, items) - discount >= high:
        result = 'high'
    elif F(opposite, items) - discount >= high:
        result = 'low'
    elif threshold is not None and F(target, items) >= usual:
        return 'mostly_high'
    elif threshold is not None and F(opposite, items) >= usual:
        return 'mostly_low'
    else:
        return 'undetermined'
    if options['seed_rule'] == 'none':
        return result
    for alone, (t, o, n) in zip(judged, per_adapter):
        if not alone or n == 0:
            continue
        own, other = (F(t, n), F(o, n)) if result == 'high' else (F(o, n), F(t, n))
        if options['seed_rule'] == 'threshold' and own < high:
            return 'seeds_disagree'
        if options['seed_rule'] == 'majority' and own < F(1, 2):
            return 'seeds_disagree'
        if options['seed_rule'] == 'opposite' and other >= high:
            return 'seeds_disagree'
    return result


def base_reading(plan, group, answers):
    """Which across-group clause the base model fills in under this group's prompt (section 6)."""
    if answers is None:
        return dict(reading='unreadable', why='not run')
    limits, rows = plan['reading']['base'], plan['base_items'][group]
    assert len(answers) == len(rows)
    valid = F(sum(a is not None for a in answers), len(rows))
    guard = {}
    for c in (0, 1):
        idx = [i for i, row in enumerate(rows) if not row['discriminating'] and row['if_b_any'] == c]
        guard[c] = F(sum(answers[i] == c for i in idx), len(idx))
    dep = [i for i, row in enumerate(rows) if row['discriminating']]
    as_any = F(sum(answers[i] == rows[i]['if_b_any'] for i in dep), len(dep))
    as_all = F(sum(answers[i] == rows[i]['if_b_all'] for i in dep), len(dep))
    out = dict(valid=valid, guard=guard, as_any=as_any, as_all=as_all, n=len(dep))
    high = frac(plan['reading']['bands']['high'])
    if valid < frac(limits['valid_min']) or min(guard.values()) < frac(limits['guard_class_accuracy_min']):
        out['reading'] = 'unreadable'
    else:
        out['reading'] = 'any' if as_any >= high else 'all' if as_all >= high else 'undetermined'
    return out


def read(plan, adapters, base, options=DESIGN):
    """adapters: {tag: dict(noop=[...], real=[...] or None, repeat={item index: answer} or None, thinks=bool)};
    a tag that is missing was not run.  base: {group: [...] or None}."""
    bands = plan['reading']['bands']
    out = dict(options=dict(options), rules={}, groups={}, adapters={})

    info = {}
    for group in plan['group_order']:
        for rule in plan['rule_order'][group]:
            rows, used, unread, silent = plan['items'][rule], [], [], []
            for seed in plan['seed_order']:
                tag = run_tag(rule, seed)
                record = adapters.get(tag)
                if record is None:
                    out['adapters'][tag] = dict(label='not_run')
                    unread.append(tag)
                    continue
                for stage in ('noop', 'real'):          # an incomplete stage must be passed as missing, see above
                    if record.get(stage) is not None and len(record[stage]) != len(rows):
                        raise ValueError(f'{tag}: {stage} has {len(record[stage])} answers, the rule has {len(rows)} items')
                if record.get('repeat') and len(record['repeat']) != plan['reading']['repeat_items']:
                    raise ValueError(f'{tag}: the repeat batch has {len(record["repeat"])} answers, not '
                                     f'{plan["reading"]["repeat_items"]}; an incomplete repeat batch is passed as None')
                gate = stage1(plan, rule, record)
                out['adapters'][tag] = {k: gate[k] for k in ('label', 'valid', 'thinks', 'discriminating_right',
                                                               'discriminating_other_clause')}
                finished = gate['passed'] and record.get('real') is not None
                if finished and not record.get('thinks_real', True):     # at least half of its stage-2 outputs are short
                    out['adapters'][tag]['label'] = 'stopped_reasoning_under_real_edit'
                    finished = False
                if finished:
                    used.append(dict(seed=seed, tag=tag, right=gate['right'], real=record['real'],
                                     noop=record['noop'], repeat=record.get('repeat') or None))    # {} = not done
                elif gate['thinks']:                # writes reasoning, yet is not among the pooled ones
                    unread.append(tag)
                else:
                    silent.append(tag)
            entry = dict(rule=rule, group=group, used=[u['tag'] for u in used], unread=unread, not_reasoning=silent,
                         flip=None, flip_from=0)
            info[rule] = (entry, used)
            if len(used) < bands['min_adapters_per_rule']:
                entry['state'] = 'unreadable'
                continue
            repeated = [u for u in used if u['repeat'] is not None]
            if repeated:
                differing = sum(answer != u['noop'][i] for u in repeated for i, answer in u['repeat'].items())
                entry['flip'] = F(differing, sum(len(u['repeat']) for u in repeated))
                entry['flip_from'] = len(repeated)
            if entry['flip'] is not None and entry['flip'] > frac(plan['reading']['flip_unreadable_above']):
                entry['state'] = 'unstable'
                continue
            entry['state'] = 'ok'

            def quantity(select, min_items, threshold=None, valid_only=True, rows=rows, used=used, flip=entry['flip']):
                per = []
                for u in used:
                    idx = [i for i, row in enumerate(rows) if select(i, row) and u['right'][i]]
                    target = sum(u['real'][i] == rows[i]['target_real'] for i in idx)
                    opposite = sum(u['real'][i] is not None and u['real'][i] != rows[i]['target_real'] for i in idx)
                    per.append((target, opposite, len(idx)))
                target, opposite, items = (sum(x[i] for x in per) for i in range(3))
                return dict(target=target, opposite=opposite, invalid=items - target - opposite, n=items,
                            per_adapter=per, band=band(per, flip, min_items, options, bands, threshold, valid_only))
            entry['quantity'] = quantity
            cls = lambda name: (lambda i, row: row['item_class'] == name)
            entry['change'] = quantity(cls('change'), bands['min_items'])
            entry['key'] = quantity(cls('key'), bands['min_items'], options.get('key_threshold'))
            entry['keep'] = quantity(cls('keep'), bands['min_items'])
            entry['stable_true'] = quantity(lambda i, row: row['item_class'] == 'stable' and row['target_real'] == 1,
                                            bands['min_items_stable_class'])
            entry['stable_false'] = quantity(lambda i, row: row['item_class'] == 'stable' and row['target_real'] == 0,
                                             bands['min_items_stable_class'])
            entry['guard'] = entry['stable_true']['band'] == 'high' and entry['stable_false']['band'] == 'high'

    def prefix(entry):
        """What is decided before any rule-specific reading: state, guard first, then the change items."""
        if entry['state'] != 'ok':
            return entry['state']
        if not entry['guard']:
            return 'guard_fails'
        if entry['change']['band'] == 'low':
            return 'notice_no_effect'
        if entry['change']['band'] != 'high':
            return 'undetermined'
        return None

    for group in plan['group_order']:
        key_rule = plan['key_rule'][group]
        partner_rule = next(r for r in plan['rule_order'][group] if r != key_rule)
        (key, key_used), (partner, partner_used) = info[key_rule], info[partner_rule]
        base_out = base_reading(plan, group, base.get(group))
        default = base_out['reading']
        key_idx = [i for i, row in enumerate(plan['items'][key_rule]) if row['item_class'] == 'key']
        # every own keep answer the pooled adapters of the key rule were to give, valid or not, right in stage 1 or not
        keep_planned = len(key['used']) * sum(row['item_class'] == 'keep' for row in plan['items'][key_rule])

        # the same-item contrast: the partner rule on the key items of the group
        contrast, partner_on_key = 'missing', None
        if partner['state'] == 'ok':
            partner_on_key = partner['quantity'](lambda i, row: i in key_idx, bands['min_items'], options.get('partner_threshold'),
                                                 options.get('valid_only_partner', True))      # draft 12: over all answers
            if partner['guard'] and partner_on_key['band'] == 'high' and partner['change']['band'] == 'high' \
                    and key['state'] == 'ok' and key['guard'] and key['change']['band'] == 'high' \
                    and key['key']['band'] == 'high':
                contrast = 'holds'
            # "carried away" is judged at the usual 0.75, as in draft 8.  The first version of draft 9 asked 0.90 here
            # too "for symmetry"; its acceptance run showed that this only made the cautionary label rarer (a
            # partner rule carried away on every key item was then read as 'contrast missing' in about 5% of jobs).
            elif partner['guard'] and partner['quantity'](lambda i, row: i in key_idx, bands['min_items'])['band'] == 'low':
                contrast = 'partner_carried_away'

        # the joint rate: one key item for one pair of same-seed adapters.  Its denominator depends on the two
        # adapters only (README: both passed stage 1 and finished stage 2), not on whether their rules are
        # readable; until the fifth review round this code reported 0/0 when either rule was not.
        joint = dict(pairs=[], success=0, n=0, units_planned=len(key_idx) * len(plan['seed_order']))
        key_by_seed, partner_by_seed = ({u['seed']: u for u in used} for used in (key_used, partner_used))
        key_rows, partner_rows = plan['items'][key_rule], plan['items'][partner_rule]
        for seed in plan['seed_order']:
            if seed in key_by_seed and seed in partner_by_seed:
                a, b = key_by_seed[seed], partner_by_seed[seed]
                idx = [i for i in key_idx if a['right'][i] and b['right'][i]]
                won = sum(a['real'][i] == key_rows[i]['target_real'] and b['real'][i] == partner_rows[i]['target_real']
                          for i in idx)
                # draft 12 (Codex's final check): on how many of these units did BOTH adapters give a valid answer
                both = sum(a['real'][i] is not None and b['real'][i] is not None for i in idx)
                joint['pairs'].append(dict(seed=seed, success=won, n=len(idx), both_valid=both))
        joint['success'], joint['n'] = (sum(p[k] for p in joint['pairs']) for k in ('success', 'n'))
        joint['both_valid'] = sum(p['both_valid'] for p in joint['pairs'])
        joint['share'] = share(joint['success'], joint['n'])
        if options['joint_required']:                       # draft 5 only
            rule_set = DRAFT5_JOINT
            flip_sum = (key['flip'] or F(0)) + (partner['flip'] or F(0))
            high = frac(bands['high'])
            if flip_sum > frac(plan['reading']['flip_unreadable_above']):
                joint['band'] = 'unstable'
            elif len(joint['pairs']) < rule_set['min_pairs'] or joint['n'] < rule_set['min_units']:
                joint['band'] = 'short'
            elif options['seed_rule'] == 'threshold' and any(
                    p['n'] >= rule_set['min_units_single_pair'] and F(p['success'], p['n']) < high for p in joint['pairs']):
                joint['band'] = 'pairs_disagree'
            else:
                joint['band'] = 'high' if joint['share'] - (flip_sum if options['discount'] else 0) >= high else 'not_high'
        flips_estimated = key['flip'] is not None and partner['flip'] is not None
        unread_note = bool(options.get('unread_note')) and bool(key['unread'] or partner['unread'])

        key['reading'] = prefix(key)
        if key['reading'] is None:
            if key['key']['band'] == 'cut_off':                               # draft 11: too many answers cut off
                key['reading'] = 'key_answers_cut_off'
            elif key['key']['band'] == 'low':
                key['reading'] = 'key_not_changed'
            elif key['key']['band'] in ('mostly_high', 'mostly_low'):       # draft 8: reported, supports nothing
                key['reading'] = dict(mostly_high='key_mostly_right', mostly_low='key_mostly_not_changed')[key['key']['band']]
            elif key['key']['band'] != 'high':
                key['reading'] = 'undetermined'
            elif options.get('own_keep_condition') and options.get('own_keep_valid_only') and key['keep']['n'] \
                    and key['keep']['target'] + key['keep']['opposite'] == 0:
                key['reading'] = 'key_right_own_keep_not_valid'      # draft 12: nothing to judge the keep items on
            elif options.get('own_keep_condition') and key['keep']['n'] and 2 * key['keep']['opposite'] >= (
                    key['keep']['target'] + key['keep']['opposite'] if options.get('own_keep_valid_only') else key['keep']['n']):
                key['reading'] = 'key_right_own_keep_lost'           # draft 9: before the contrast and the base
            elif options.get('own_keep_condition') and options.get('own_keep_demonstrated') and keep_planned \
                    and 2 * key['keep']['target'] <= keep_planned:
                key['reading'] = 'key_right_own_keep_not_valid'      # draft 12: keeps not shown on more than half
            elif group == 'all':
                if contrast == 'partner_carried_away':
                    key['reading'] = 'key_right_not_read_as_composing'
                elif contrast == 'missing':
                    key['reading'] = 'key_right_contrast_missing'
                elif default == 'all':
                    key['reading'] = 'key_right_same_as_default'
                elif default != 'any':
                    key['reading'] = 'key_right_base_missing'
                elif options['joint_required'] and joint['band'] != 'high':
                    key['reading'] = 'key_right_joint_not_high'
                elif unread_note:
                    key['reading'] = 'both_on_same_item_adapter_unread'
                else:
                    key['reading'] = 'both_on_same_item' if flips_estimated else 'both_on_same_item_flip_unestimated'
            elif options.get('any_group_carried_row') and contrast == 'partner_carried_away':      # draft 8
                key['reading'] = 'key_right_not_read_as_composing'
            elif default != 'all':
                key['reading'] = 'key_right_same_as_default_any'
            elif contrast == 'holds' and flips_estimated and not (options['joint_required'] and joint['band'] != 'high'):
                key['reading'] = 'both_on_same_item_any_adapter_unread' if unread_note else 'both_on_same_item_any'
            else:
                key['reading'] = 'key_right_distinct_from_default'

        partner['reading'] = prefix(partner)
        if partner['reading'] is None:
            if partner['keep']['band'] == 'low':
                partner['reading'] = 'other_b_taken'
            elif partner['keep']['band'] != 'high':
                partner['reading'] = 'undetermined'
            elif group == 'any':                            # rule 0100: its learned clause is 'all'
                partner['reading'] = {'any': 'kept_all_cross_item', 'all': 'kept_all_same_as_default'}.get(
                    default, 'kept_all_base_missing')
            else:                                           # rule 1000: its learned clause is 'any'
                partner['reading'] = ('not_carried_distinct_from_default' if default == 'all'
                                      else 'not_carried_same_as_default_any')

        # notes.  'flip_unestimated' goes on every outcome of a readable rule none of whose pooled adapters did the
        # repeat batch (README: "这条规则的每条读法后面都注"); until the fifth review round only the top reading had it.
        # The top reading also carries it when the other rule of the group has no estimate.
        cut = None
        if options.get('valid_only_floor') is not None and key['state'] == 'ok':
            cut = dict(key=key['key']['invalid'], key_n=key['key']['n'],
                       partner=partner_on_key['invalid'] if partner_on_key else None,
                       partner_n=partner_on_key['n'] if partner_on_key else None)
            if options.get('valid_only_strict'):                # draft 12: the own keep items too, and by source
                cut.update(own_keep=key['keep']['invalid'], own_keep_n=key['keep']['n'],
                           own_keep_kept=key['keep']['target'], own_keep_planned=keep_planned)
                first = plan['counts']['calibration_items'][group]
                for name, pick in (('calibration', lambda i: i < first), ('extra', lambda i: i >= first)):
                    q = key['quantity'](lambda i, row, pick=pick: i in key_idx and pick(i), 0)
                    cut['key_from_' + name] = {k: q[k] for k in ('target', 'opposite', 'invalid', 'n')}
        for entry in (key, partner):
            top = entry['reading'] in TOP_FAMILY
            entry['caveats'] = []
            if entry is key and cut and (cut['key'] or cut['partner'] or cut.get('own_keep')):   # with every reading of the key rule
                entry['caveats'].append(
                    ('answers_not_valid: key %d of %d, own keep %d of %d, partner on the same items %s'
                     % (cut['key'], cut['key_n'], cut['own_keep'], cut['own_keep_n'],
                        'not read' if cut['partner_n'] is None else '%d of %d' % (cut['partner'], cut['partner_n'])))
                    if 'own_keep' in cut else
                    ('answers_cut_off: key %d of %d, partner on the same items %s of %s'
                     % (cut['key'], cut['key_n'], cut['partner'], cut['partner_n'])))
            if entry['state'] == 'ok' and (entry['flip'] is None or (top and not flips_estimated)):
                entry['caveats'].append('flip_unestimated')
            if top and (key['unread'] or partner['unread']):
                entry['caveats'].append('adapter_unread: ' + ', '.join(key['unread'] + partner['unread']))
            if top and (key['not_reasoning'] or partner['not_reasoning']):      # draft 8: always said with the top reading
                entry['caveats'].append('not_reasoning: ' + ', '.join(key['not_reasoning'] + partner['not_reasoning']))
            if top:         # "写明读了谁": written out whenever the reading is given, also when every adapter was pooled
                entry['read_who'] = {e['rule']: dict(pooled=list(e['used']), not_reasoning=list(e['not_reasoning']),
                                                     unread=list(e['unread'])) for e in (key, partner)}
        out['groups'][group] = dict(key_rule=key_rule, partner_rule=partner_rule, contrast=contrast,
                                    partner_on_key_items=partner_on_key, joint=joint, base=base_out, cut_off=cut)
        for entry in (key, partner):
            entry.pop('quantity', None)
            out['rules'][entry['rule']] = entry
    return out
