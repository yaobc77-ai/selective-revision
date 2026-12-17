"""Validate the scope study before any training. No imports from generators or model code.

The input root contains <block>/<history>/*.jsonl, with eight independent
blocks unless --blocks selects a non-certifying diagnostic subset.  The
answer oracle evaluates all four programs simultaneously, bottom-up.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import NamedTuple


class Violation(ValueError):
    pass


def need(ok, detail):
    if not ok:
        raise Violation(detail)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(x):
    return hashlib.sha256((x if isinstance(x, str) else encode(x)).encode('utf-8')).hexdigest()


HISTORIES = ('0100', '1000')
EXT = ('X', 'Y', 'K', 'Z')
ROLES = EXT + ('T', 'F0')
OLD = ('B0', 'N0I', 'N0O')
NEW = ('N1I', 'N1O')
ALL_CONDS = OLD + NEW + ('FP', 'FQ', 'R')
ALGOS = ('ALL', 'ANY', 'P', 'Q')
TRUTH = {'X': (0,1,0,1), 'Y': (0,1,1,0), 'K': (0,1,1,1),
         'Z': (0,1,0,0), 'T': (1,1,1,1), 'F0': (0,0,0,0)}
NROW = {'stage1': 640, 'pre': 1248, 'base': 128,
        'U_train': 1760, 'D_train': 1760, 'U_eval': 3904, 'D_eval': 3904}
DIMS = {'4x4': 8, '4x3': 16, '3x5': 16, 'nested': 8}
# X,Y,K,Z each represented by sorted numbers of true members per group.
SHAPES = {
    '4x4': (('0124', '1123', '1114', '0223'),
            ('0134', '1223', '1124', '0233'),
            ('0224', '1133', '1124', '0233'),
            ('0234', '1233', '1224', '0333')),
    '4x3': (('0123', '1122', '1113', '0222'),),
    '3x5': (('025', '124', '115', '034'), ('035', '134', '125', '044')),
}


def algorithm(history, condition):
    need(history in HISTORIES and condition in ALL_CONDS, 'unknown history or condition')
    if condition in OLD + ('R',):
        return 'ALL' if history == '0100' else 'ANY'
    if condition in ('FP', 'FQ'):
        return condition[1]
    return 'P' if (history == '0100') == (condition == 'N1I') else 'Q'


class Derivation(NamedTuple):
    values: tuple
    groups: tuple
    leaves: frozenset
    true_counts: str
    signature: str
    graph_signature: str
    effective_shape: str
    qpos: int
    qrank: int
    qchildren: tuple
    truth_count: int


def oracle(state, query):
    """Topological evaluation. A node's four answers use separate child values."""
    facts, events, results = state['facts'], state['events'], state['results']
    lookup = {x['id']: x for x in facts}
    pending = {x['id']: x['groups'] for x in results}
    ids = set(lookup) | set(pending)
    need(lookup and pending and query in pending and len(ids) == len(facts) + len(results),
         'duplicate, missing or invalid object identifier')
    revoked = defaultdict(list)
    for e in events:
        need(e['target'] in lookup and type(e['version']) is int, 'invalid revocation')
        revoked[e['target']].append((e['scope'], e['version']))
    values, deps, structure, child_values = {}, {}, {}, {}
    for name, fact in lookup.items():
        need(type(fact['active']) is bool and type(fact['version']) is int, 'malformed fact')
        key = (fact['scope'], fact['version'])
        valid = int(fact['active'] and key not in revoked[name])
        values[name] = (valid,) * 4
        deps[name] = frozenset((name,))
        structure[name] = ('f', *key, fact['active'], tuple(sorted(revoked[name])))
    while pending:
        resolved = []
        for n, groups in pending.items():
            need(groups and all(groups), 'empty support/group')
            if not all(child in values for g in groups for child in g):
                continue
            # P requires every group to have a true child, Q at least one all-true group.
            counts = [tuple(sum(values[child][j] for child in g) for g in groups)
                      for j in range(4)]
            valid = (tuple(int(x == len(g)) for x, g in zip(counts[0], groups)),
                     tuple(int(x > 0) for x in counts[1]),
                     tuple(int(x > 0) for x in counts[2]),
                     tuple(int(x == len(g)) for x, g in zip(counts[3], groups)))
            values[n] = (min(valid[0]), max(valid[1]), min(valid[2]), max(valid[3]))
            deps[n] = frozenset().union(*(deps[c] for g in groups for c in g))
            structure[n] = ('r', tuple(sorted(tuple(sorted(structure[c] for c in g))
                                              for g in groups)))
            child_values[n] = tuple(tuple(values[c] for c in g) for g in groups)
            if n == query:
                qgroups, qcounts, qvalid = groups, counts, valid
            resolved.append(n)
        need(resolved, 'cycle or missing graph endpoint')
        for n in resolved:
            del pending[n]
    qpos = next(i for i,r in enumerate(results) if r['id'] == query)
    sizes = sorted(map(len, qgroups))
    flat = tuple(c for g in qgroups for c in g)
    simple = all(c in lookup for c in flat)
    if simple:
        need(len(flat) == len(set(flat)), 'repeated leaf inside a flat query')
    shape = (f'{len(sizes)}x{sizes[0]}' if sizes[0] == sizes[-1] else 'uneven') if simple else 'nested'
    canonical = digest(sorted(structure[r['id']] for r in results))
    return Derivation(values[query], qvalid, deps[query],
                      ''.join(map(str, sorted(qcounts[0]))), digest(structure[query]),
                      canonical, shape, qpos, sorted(r['id'] for r in results).index(query),
                      child_values[query],
                      sum(values[f][0] for f in deps[query]))


def verify_role(role, proof, panel):
    if role in TRUTH:
        need(proof.values == TRUTH[role], ('role conflicts with graph', role, proof.values))
        if proof.effective_shape == 'nested' and role in EXT:
            verify_nested(proof, role)
    elif role in ('W1','W2'):
        need(proof.effective_shape == 'uneven' and proof.values == TRUTH['K' if role=='W1' else 'Z'],
             'unequal-width old probe fails to distinguish one layer')
    elif panel == 'nested':
        if role in ('AX','AY','BX','BY'):
            need(proof.values == TRUTH[role[-1]], ('bad isolated child', role))
        else:
            need(role in ('00','01','10','11') and proof.values == (0,1,int(role[0]),int(role[1])),
                 ('bad nested control', role, proof.values))
    else:
        raise Violation(('invalid role', role))


def verify_nested(proof, role):
    groups = [list(g) for g in proof.qchildren]
    need(len(groups) == 2 and all(len(g) == 2 for g in groups), 'unexpected depth-control root')
    expected = {'X': 'XX', 'Y': 'YY', 'K': 'YX', 'Z': 'XY'}[role]
    for fixed, child in zip(('F0','T'), expected):
        match = [g for g in groups if TRUTH[fixed] in g and TRUTH[child] in g]
        need(len(match) == 1, ('nested wiring mismatch', role, fixed))
        groups.remove(match[0])


def old_counter(hist, count):
    need(count % 16 == 0, 'bad old-count multiplicity')
    k = count // 16
    roles = {x: k for x in EXT + ('W1','W2')}
    roles['T'], roles['F0'] = (8*k,2*k) if hist == '0100' else (2*k,8*k)
    return Counter(roles)


def check_equal(left, right, what):
    if left != right:
        if isinstance(left, Counter) and isinstance(right, Counter):
            raise Violation((what, 'surplus', (left-right).most_common(4),
                             'missing', (right-left).most_common(4)))
        raise Violation(what)


# Parsing is intentionally independent, with a fixed grammar whitelist. Anything else in
# the model-visible input (including a trailing extra instruction or gold answer) fails.
SYMBOLIC = (
    'Decide whether the queried result is valid using your learned validity procedure.',
    'An inactive fact is invalid. An active fact is valid unless a revocation for it matches both its scope and version.',
    'The member criterion determines how many valid members make a support group valid. '
    'The group criterion determines how many valid support groups make a result valid. '
    'Apply the same criteria at every level. Archiving has no effect on validity.',
)
SCENES = {
    'grant review': ('document','file','application'),
    'service review': ('receipt','folder','claim'),
    'course review': ('submission','portfolio','request'),
    'warehouse intake': ('record','packet','shipment'),
}
N = r'([a-zA-Z0-9_]+)'
SYMBOL_FACT = re.compile(r'Fact '+N+r': active=(true|false), scope='+N+r', version=(\d+)\.')
SYMBOL_EV = re.compile(r'Revoke '+N+r': scope='+N+r', version=(\d+)\.')
SYMBOL_RES = re.compile(r'Result '+N+r': support groups \[([^\n]+)\]\.')
POLICY_EV = re.compile(r'A withdrawal notice for '+N+' names scope '+N+r' and version (\d+)\.')
SEP = re.compile(r'\] \| \[')


def parsed_local(history, who, quant):
    actual = 'all' if history == '0100' else 'any'
    return ('N0' if actual == quant else 'N1') + who


def parse_symbolic(lines, history, explicit):
    need(tuple(lines[:3]) == SYMBOLIC, 'unexpected preamble or side channel')
    i = 3
    if explicit:
        m = re.fullmatch(r'Original procedure: the member criterion is (all|any) and the group criterion is \1\.', lines[i])
        need(m and (m[1] == 'all') == (history == '0100'), 'misstated original rules')
        i += 1
    text = lines[i]
    if text == 'State:':
        condition = 'B0'
    else:
        m = re.fullmatch(r'For this decision, set the (member|group) criterion to (all|any)\. Keep the other criterion unchanged\.', text)
        if m:
            condition = parsed_local(history, 'I' if m[1] == 'member' else 'O', m[2])
        elif text == 'For this decision, set the archiving criterion to any. Keep the other criteria unchanged.':
            condition = 'R'
        else:
            m = re.fullmatch(r'For this decision, use this complete procedure: the member criterion is (all|any) and the group criterion is (all|any)\.', text)
            need(m and m[1] != m[2], 'unrecognized full or local rule')
            condition = 'FP' if m[1] == 'any' else 'FQ'
        i += 1
    need(lines[i] == 'State:', 'missing state')
    status = {'facts': [], 'results': [], 'events': []}
    for line in lines[i+1:-1]:
        if m := SYMBOL_FACT.fullmatch(line):
            status['facts'].append(dict(id=m[1], active=m[2]=='true', scope=m[3],version=int(m[4])))
        elif m := SYMBOL_EV.fullmatch(line):
            status['events'].append(dict(target=m[1],scope=m[2],version=int(m[3])))
        elif m := SYMBOL_RES.fullmatch(line):
            groups = [group.split(', ') for group in SEP.split(m[2])]
            status['results'].append(dict(id=m[1],groups=groups))
        else:
            raise Violation('unknown symbolic statement')
    m = re.fullmatch('Query: is result '+N+r' valid\?', lines[-1])
    need(m, 'invalid symbolic query')
    return status, m[1], condition, ''


def parse_policy(lines, history, explicit, variant):
    scene = re.fullmatch(r'Use the standing policy for ([a-z ]+)\.', lines[0])
    need(scene and scene[1] in SCENES, 'unknown policy scene')
    noun, group, result = SCENES[scene[1]]
    article = 'an' if result == 'application' else 'a'
    need(lines[1] == f'An inactive {noun} is invalid. An active {noun} is valid unless its withdrawal notice matches both its scope and version.'
         and lines[2] == f'A {group} may list a {noun} or another {result}. Use the same policy for every {result}, including those listed inside a {group}.',
         'invalid policy definitions')
    i = 3
    if explicit:
        old = 'all' if history == '0100' else 'at least one'
        need(lines[3] == f'Standing requirements: {old} of the entries in each {group} must be valid for it to qualify. To be valid, {article} {result} must have {old} of its {group}s qualify.',
             'policy explicit old rule differs')
        i += 1
    clause = {
        f'threshold governs how many entries in a {group} must be valid for the {group} to qualify.': ('I',0),
        f'threshold governs how many {group}s in {article} {result} must qualify for the {result} to be valid.': ('O',0),
        f'requirement specifies the number of valid entries needed to qualify a {group}.': ('I',1),
        f'requirement specifies the number of qualifying {group}s needed to validate {article} {result}.': ('O',1),
    }
    labels = []
    for k, marker in enumerate(('The first ', 'The second ')):
        phrase = lines[i+k]
        need(phrase.startswith(marker) and phrase[len(marker):] in clause, 'unrecognized policy clause')
        labels.append(clause[phrase[len(marker):]])
    order = labels[0][0] + labels[1][0]
    style = labels[0][1]
    need(order in ('IO','OI') and order == ('IO' if explicit else variant) and labels[1][1] == style,
         'wrong policy order or style')
    rule = (r'For this decision, change only the (first|second) threshold to require (all|at least one)\. Leave the other threshold unchanged\.'
            if style == 0 else r'In this review, the (former|latter) of these two requirements now calls for (all|at least one)\. The other stays in force\.')
    change = re.fullmatch(rule, lines[i+2])
    need(change, 'cannot recover policy change')
    role = order[0 if change[1] in ('first','former') else 1]
    condition = parsed_local(history, role, 'any' if change[2]=='at least one' else 'all')
    fact_line = re.compile(noun.capitalize()+' '+N+' is (active|inactive) in scope '+N+r' at version (\d+)\.')
    group_line = re.compile('In '+result+' '+N+', '+group+r' (\d+) lists (.+)\.')
    facts, events, groups = [], [], {}
    for line in lines[i+3:-1]:
        if m := fact_line.fullmatch(line):
            facts.append(dict(id=m[1],active=m[2]=='active',scope=m[3],version=int(m[4])))
        elif m := POLICY_EV.fullmatch(line):
            events.append(dict(target=m[1],scope=m[2],version=int(m[3])))
        elif m := group_line.fullmatch(line):
            gs = groups.setdefault(m[1], [])
            need(int(m[2]) == len(gs)+1, 'misnumbered policy groups')
            gs.append(m[3].split(', '))
        else:
            raise Violation('unknown policy statement')
    query = re.fullmatch('Under the current policy, is '+result+' '+N+r' valid\?',lines[-1])
    need(query, 'invalid policy query')
    return dict(facts=facts,events=events,results=[dict(id=q,groups=g) for q,g in groups.items()]),query[1],condition,scene[1]+'/'+str(style)


def decode(row):
    lines = row['prompt'].split('\n')
    need(lines[-2:] == ['Your final answer must be exactly false or true.', 'Answer:'],
         'answer leakage, trailing text or wrong format instruction')
    explicit = row['panel'] == 'explicit'
    policy = row['panel'] == 'policy' or (explicit and row['variant'] == 'policy')
    if policy:
        result = parse_policy(lines[:-2], row['history'], explicit, row['variant'])
    else:
        result = parse_symbolic(lines[:-2], row['history'], explicit)
    state, query, condition, scene = result
    need((state, query, condition) == (row['state'],row['query'],row['condition']),
         'text-state, query or rule disagreement')
    return result


@dataclass(frozen=True)
class Record:
    id: str
    family: str
    panel: str
    layer: str
    condition: str
    role: str
    variant: str
    query: str
    algo: str
    target: int
    full: str
    skeleton: str
    scene: str
    frame: str
    facts: str
    result_order: str
    profile: str
    step: int
    slot: int
    source: str
    data: Derivation

    def key(self):
        return self.family, self.panel, self.variant, self.condition, self.role

    def payload(self):
        return self.full, self.target, self.algo, self.layer

    def without_id(self):
        return self.frame, self.query, self.algo, self.target


def config(data_by_role, layer):
    need(set(EXT).issubset(data_by_role), ('bad contrast inventory', layer))
    key = tuple(data_by_role[r].data.true_counts for r in EXT)
    need(key in SHAPES[layer], ('unsupported contrast', layer, key))
    index = SHAPES[layer].index(key)
    tag = {'4x4': ('7','8a','8b','9'), '4x3': ('6',), '3x5': ('7','8')}[layer][index]
    need(all(r.profile==tag for r in data_by_role.values()),('incorrect structural profile', layer, key))
    return index


class Auditor:
    def __init__(self, root):
        self.root = Path(root)
        self.prompts = {}
        self.origins = {}
        self.observed = {}
        self.worlds = {}
        self.canonical_train = {}
        self.training_aliases = 0
        self.signatures = set()
        self.checks = []
        self.n = 0
        self.files = {}
        self.location = None
        self.oracle_cache = {}
        self.group_commitment = hashlib.sha256()
        self.seen_ids = set()

    def read(self, block, history, name):
        path = self.root / block / history / (name + '.jsonl')
        size = NROW[name]
        records = []
        sha = hashlib.sha256()
        self.location = str(path)
        self.oracle_cache.clear()
        with path.open('rb') as f:
            for i, line in enumerate(f):
                self.location = f'{path}:{i+1}'
                sha.update(line)
                r = json.loads(line)
                need(type(r['id']) is str and r['id'] and r['id'] not in self.seen_ids,
                     ('duplicate or missing id',r.get('id')))
                self.seen_ids.add(r['id'])
                need(str(r['block']).zfill(2) == block and r['history'] == history,
                     'directory and content disagree')
                state,q,c,scene = decode(r)
                frame = digest(state)
                alg = algorithm(history,c)
                need(alg == r['algo'], 'wrong algorithm')
                key = (frame,q)
                proof = self.oracle_cache.get(key)
                if proof is None:
                    proof = self.oracle_cache[key] = oracle(state,q)
                need(type(r['target']) is int and r['target'] == proof.values[ALGOS.index(alg)],
                     ('incorrect target', r['id'], r['target'], alg, proof.values))
                verify_role(r['role'],proof,r['panel'])
                need(r['layer'] == proof.effective_shape or r['panel']=='nested',
                     ('declared shape differs',r['layer'],proof.effective_shape))
                training = name in ('stage1','U_train','D_train')
                if training:
                    expected_step = (1 if name=='stage1' else 161) + i//4
                    need(r['step']==expected_step and r['slot']==i%4+1, 'step or slot not aligned')
                    need(r['layer'] in ('4x4','uneven'), 'training on held-out dimensions')
                    need(len(state['results']) == 4, 'unbalanced result count')
                if r['layer'] in SHAPES:
                    expected_size = int(r['layer'][0])*int(r['layer'][2])
                    need(len(proof.leaves)==len(state['facts'])==expected_size, 'missing reachable leaves')
                    if r['role'] in EXT:
                        labels={'4x4':('7','8a','8b','9'), '4x3':('6',), '3x5':('7','8')}
                        j=labels[r['layer']].index(r['profile'])
                        need(proof.true_counts==SHAPES[r['layer']][j][EXT.index(r['role'])],
                             'flat profile and semantic role disagree')
                need(all(re.fullmatch(r'f[1-9][0-9]', fact['id']) for fact in state['facts'])
                     and all(re.fullmatch(r'r[1-9][0-9]', root['id']) for root in state['results']),
                     'identifier has unintended semantic channel')
                need(all(re.fullmatch(r's[1-9][0-9]', f['scope']) and 10<=f['version']<=99
                         for f in state['facts'] + state['events']), 'unexpected scope or version')
                if 'group_truths' in r:
                    need(tuple(r['group_truths']) == proof.groups[ALGOS.index(alg)],'wrong stored group truths')
                full = digest(r['prompt'])
                skeleton = (digest(r['prompt'].rsplit('Query: is result ',1)[0])
                            if r['panel']=='swap' else '')
                item = Record(r['id'],r['family'],r['panel'],r['layer'],c,r['role'],r['variant'],q,alg,
                              r['target'],full,skeleton,scene,frame,
                              digest([state['facts'],state['events']]),digest(state['results']),
                              r['profile'],r.get('step',0),r.get('slot',0),r.get('source_id',''),proof)
                records.append(item)
                self.group_commitment.update(encode([r['id'],proof.values,proof.groups]).encode())
                if training or r['panel']=='main':
                    self.track_origin(block, item, training)
                self.n += 1
        need(len(records)==size, ('file length', name,len(records),size))
        self.files[block+'/'+history+'/'+path.name] = {'sha256':sha.hexdigest(),'rows':size}
        return records

    def track_origin(self, block, item, train):
        mode = 'training' if train else 'test'
        owner = (mode,block,item.family)
        existing = self.origins.setdefault(item.family,(mode,block))
        need(existing == (mode,block), ('family source reused',owner,existing))
        for table, identifier in ((self.prompts,item.full),(self.worlds,item.frame)):
            prior = table.setdefault(identifier,owner)
            need(prior == owner, ('same input or world reused across sources',owner,prior))
        sig = item.data.graph_signature
        prior = self.observed.setdefault(sig,owner)
        if prior != owner:
            if not train or prior[0] != 'training':
                raise Violation(('de-identified graph repeated across test sources',owner,prior))
            self.training_aliases += 1
        if train:
            self.canonical_train.setdefault(item.data.signature, owner)
        else:
            self.signatures.add(item.data.signature)

    def compare_branch(self, history, a, b):
        check_equal(Counter(r.without_id() for r in a),Counter(r.without_id() for r in b),
                    'algorithm × input graph × query × target multiset')
        for u,d in zip(a,b):
            need((u.panel,u.family,u.condition,u.algo,u.target,u.step,u.slot,u.frame) ==
                 (d.panel,d.family,d.condition,d.algo,d.target,d.step,d.slot,d.frame),
                 ('branch position mismatch',u.id,d.id))
            if u.panel == 'swap':
                need(u.skeleton == d.skeleton and len(u.query)==len(d.query) and u.query!=d.query,
                     ('non-query difference on swap',u.id,d.id))
                need((u.role in ('K','Z')) == (u.condition in NEW)
                     and (d.role in ('X','Y')) == (d.condition in NEW), 'wrong swap direction')
                need(u.data.leaves == d.data.leaves and u.data.truth_count==d.data.truth_count,
                     'mismatched reachable facts at swap')
            else:
                need(u.panel=='common' and u.full==d.full, 'common prompt changed')

    def train(self, first, train, branch, history):
        common = [r for r in train if r.panel=='common']
        pairs = [r for r in train if r.panel=='swap']
        need(all(r.panel=='stage1' for r in first), 'wrong first-stage panel')
        need(len({r.family for r in first+common+pairs}) == 640+736+128,
             'non-independent training world assignment')
        check_equal(Counter(r.condition for r in first),Counter(B0=320,N0I=160,N0O=160),'old exposure')
        check_equal(Counter(r.condition for r in common),Counter(B0=96,N0I=48,N0O=48,N1I=128,N1O=128,FP=128,FQ=128,R=32),
                    'common exposure')
        check_equal(Counter(r.condition for r in pairs),Counter(N1I=256,N1O=256,FP=256,FQ=256),
                    'swap exposure')
        for group in (first,common,pairs):
            for c in {r.condition for r in group}:
                rows = [r for r in group if r.condition==c]
                need(2*sum(r.target for r in rows)==len(rows),('training labels',c))
                if group is pairs:
                    continue
                if c in OLD+('R',):
                    need({r.data.values for r in rows if r.role in ('W1','W2')} ==
                         {TRUTH['K'],TRUTH['Z']}, 'missing old discrimination')
                    expected = old_counter(history,len(rows))
                elif c in NEW:
                    expected = Counter(K=48,Z=48,T=16,F0=16)
                else:
                    expected = Counter(X=48,Y=48,K=16,Z=16)
                check_equal(Counter(r.role for r in rows), expected, 'training classes '+c)
        divergence = sum(r.data.values[2] != r.data.values[3] for r in train if r.condition in NEW)
        need(divergence == (0 if branch=='U' else 512), ('N1 divergence count',branch,divergence))
        bundles = defaultdict(list)
        for r in pairs:
            bundles[r.family].append(r)
        need(len(bundles)==128,'incorrect number of exchange worlds')
        first_alg = Counter()
        profiles = Counter()
        positions = defaultdict(Counter)
        rank_positions, slot_balance = Counter(), Counter()
        for family, seq in bundles.items():
            need(len(seq)==8 and len({r.frame for r in seq})==1 and seq[-1].step==seq[0].step+1,
                 ('swap steps not paired',family))
            first_alg[seq[0].algo] += 1
            need({r.algo for r in seq} == {'P','Q'}, 'incomplete swap programs')
            need(len({(r.query,r.role) for r in seq}) == 4,'query/role changes within swap')
            for rows in [seq[:4],seq[4:]]:
                need(len({r.algo for r in rows})==1 and len({r.step for r in rows})==1
                     and {r.role for r in rows}==set(EXT) and len({r.query for r in rows})==4,
                     ('swap query coverage',family))
                need({(r.condition in NEW, r.target) for r in rows} ==
                     {(False,0),(True,0),(False,1),(True,1)}, 'unbalanced batch')
                hist = [Counter(x for r in rows if (r.condition in NEW)==n for x in r.data.true_counts) for n in (True,False)]
                check_equal(hist[0],hist[1],'local/full within-batch support histograms')
            profiles[config({r.role:r for r in seq[:4]},'4x4')] += 1
            for r in seq:
                slot_balance[r.profile,r.algo,r.role,r.slot] += 1
            for r in seq[:4]:
                positions[r.role][r.data.qpos] += 1
                rank_positions[r.profile,r.role,r.data.qpos,r.data.qrank] += 1
        check_equal(first_alg,Counter(P=64,Q=64),'P/Q step order')
        check_equal(profiles,Counter({i:32 for i in range(4)}),'4x4 swap profiles')
        need(len(rank_positions)==256 and set(rank_positions.values())=={2},
             'declaration position and anonymized rank not crossed within profile')
        need(len(slot_balance)==128 and set(slot_balance.values())=={8},
             'slot order is not balanced')
        for start in range(0,1760,220):
            need(sum(r.panel=='swap' for r in train[start:start+220])==128,
                 'common and exchange steps uneven across training')
        return {'N1_disagreements':divergence, 'N1_total':768, 'swaps':len(bundles),
                'swap_P_first':first_alg['P'], 'declaration_positions':dict(positions)}


    def evaluate(self, rows, stages, pre, base):
        need(len({r.key() for r in rows})==len(rows),'duplicate evaluation coordinate')
        lookup = {r.key():r for r in rows}
        expected = Counter(main=2304, policy=768, transform=384, nested=128, fit=192, explicit=128)
        check_equal(Counter(r.panel for r in rows),expected,'assessment totals')
        training = {r.id:r for r in stages}
        fits = []
        panels = defaultdict(list)
        for row in rows:
            if row.panel=='fit':
                src = training.get(row.source)
                need(src and src.payload()==row.payload() and
                     (src.family,src.condition,src.role,src.panel)==(row.family,row.condition,row.role,row.variant),
                     ('fit check missing exact provenance',row.id,row.source))
                fits.append(row)
            else:
                panels[row.family].append(row)
        need(len({r.source for r in fits})==192, 'duplicate training fit readout')
        check_equal(Counter(r.profile for r in fits if r.variant=='swap'),
                    Counter({'7':32,'8a':32,'8b':32,'9':32}),'fit swap profile quotas')
        check_equal(Counter(r.condition for r in fits if r.variant=='common'),
                    Counter(N1I=16,N1O=16,FP=16,FQ=16),'fit common quotas')
        need(len({r.family for r in fits if r.variant=='swap'})==16,'incomplete fit units')
        check_equal(Counter(v[0].layer for v in panels.values()),Counter(DIMS),'test strata')
        explicit = {r.key():r.payload() for r in rows if r.panel=='explicit'}
        before = {r.key():r.payload() for r in rows if r.panel=='main' and
                  (r.condition in OLD or (r.condition in NEW and r.role in EXT))}
        check_equal({r.key():r.payload() for r in pre},before,'pre/post readout mismatch')
        check_equal({r.key():r.payload() for r in base},explicit,'base/model prompt mismatch')
        need(len(before)==1248 and len(explicit)==128, 'incomplete pre/base')
        scene_counts, variants, epanels, shapes = Counter(),Counter(),Counter(),Counter()
        for fam, world in panels.items():
            layer = world[0].layer
            need(all(r.layer==layer and r.profile==world[0].profile for r in world), 'inconsistent world')
            main = {}
            for role in ROLES:
                refs = [lookup[fam,'main','',c,role] for c in ALL_CONDS]
                need(len({(r.frame,r.query) for r in refs})==1,'changed world across instructions')
                main[role] = refs[0]
            need(len({main[role].facts for role in EXT})==1,'X Y K Z facts differ')
            need(len({main[role].data.leaves for role in ROLES})==1,'test reachable facts changed')
            if layer!='nested':
                need(len({main[role].result_order for role in ROLES})==1, 'reordered flat graph')
                need(len({main[role].query for role in EXT})==4,'flat result reuse')
                shapes[layer,config(main,layer)] += 1
            else:
                need(len({main[r].query for r in ROLES})==1 and len(main['X'].data.leaves)==10,
                     'nested root or leaves changed')
                for sub in ('AX','AY','BX','BY','00','01','10','11'):
                    a,b=(lookup[fam,'nested','',c,sub] for c in NEW)
                    need((a.query,a.frame)==(b.query,b.frame),'nested diagnostic changed between scopes')
                    if sub[0] in 'AB':
                        need(a.facts==main['X'].facts and len(a.data.leaves)==4, 'invalid isolated child')
                    else:
                        need(a.result_order==main['X'].result_order,'stable depth diagnostic altered graph')
            tests = [r for r in world if r.panel=='transform']
            need(len({r.variant for r in tests})==1 and tests[0].variant in
                 ('rename','groups','facts','prune'),'invalid transforms')
            v = tests[0].variant
            variants[layer,v] += 1
            scenes = set()
            has_base = any(r.panel=='explicit' for r in world)
            if has_base:
                epanels[layer] += 1
            for role in EXT:
                ref=main[role]
                for c in NEW:
                    for order in ('IO','OI'):
                        p=lookup[fam,'policy',order,c,role]
                        scenes.add(p.scene)
                        need((p.frame,p.query)==(ref.frame,ref.query),'policy changed state')
                    t=lookup[fam,'transform',v,c,role]
                    need(t.data.signature==ref.data.signature and t.frame!=ref.frame,
                         ('not a distinct equivalent transform',v,fam))
                    if v!='prune':
                        need(t.data.graph_signature==ref.data.graph_signature,'changed nonquery graph')
                    if v=='rename':
                        need(t.query!=ref.query and not (t.data.leaves & ref.data.leaves), 'incomplete rename')
                    if v=='groups':
                        need(t.facts==ref.facts and t.query==ref.query,'group change affected facts or target')
                    if v=='facts':
                        need(t.result_order==ref.result_order and t.query==ref.query,'fact shuffle changed graph')
                    if has_base:
                        for typ in ('symbolic','policy'):
                            p=lookup[fam,'explicit',typ,c,role]
                            need((p.frame,p.query)==(ref.frame,ref.query),'explicit control changed state')
                            if typ=='policy':
                                scenes.add(p.scene)
            need(len(scenes)==1,'scenario or wording changes inside family')
            scene_counts[layer,scenes.pop()] += 1
        check_equal(epanels,Counter({s:2 for s in DIMS}),'base stratification')
        check_equal(scene_counts,Counter({(k,scene+'/'+str(n)):q//8 for k,q in DIMS.items()
                                          for scene in SCENES for n in range(2)}),'policy design')
        check_equal(variants,Counter({(k,v):q//4 for k,q in DIMS.items()
                                    for v in ('rename','groups','facts','prune')}),'transforms')
        check_equal(shapes,Counter({(l,n): DIMS[l]//len(ds) for l,ds in SHAPES.items()
                                   for n in range(len(ds))}),'heldout dimensions')
        return {r.key():r for r in rows if r.panel!='fit'}

    def history(self, block, hist):
        sets = {f:self.read(block,hist,f) for f in NROW}
        self.location = f'{block}/{hist}: design checks'
        self.compare_branch(hist,sets['U_train'],sets['D_train'])
        report, frozen = {}, None
        for branch in ('U','D'):
            stage = sets[branch+'_train']
            report[branch] = self.train(sets['stage1'],stage,branch,hist)
            current = self.evaluate(sets[branch+'_eval'],stage,sets['pre'],sets['base'])
            if frozen:
                check_equal({k:v.payload() for k,v in frozen.items()},{k:v.payload() for k,v in current.items()},
                            'U and D test prompts differ')
            else:
                frozen = current
        self.checks.append(dict(block=block,history=hist,arms=report,post_nonfit=len(frozen),
                                main_worlds=48,primary_worlds=32))
        return frozen, {r.family:r.frame for r in sets['U_train'] if r.panel=='swap'}

    def block(self, block):
        a, aa = self.history(block,'0100')
        b, bb = self.history(block,'1000')
        self.location = f'{block}: cross-history checks'
        need(aa==bb,'different exchange worlds between histories')
        need(set(a)==set(b),'evaluation keys do not align across histories')
        for key,r in a.items():
            other = b[key]
            need((r.frame,r.query)==(other.frame,other.query),'history-specific world or query')
            if r.panel!='main':
                continue
            cond = r.condition
            paired = {'N0I':'N1I','N0O':'N1O','N1I':'N0I','N1O':'N0O'}.get(cond,cond)
            alt = b[r.family,'main','',paired,r.role]
            need(r.full == alt.full,'literal input differs between counterpart histories')
            if cond in OLD[1:]+NEW and r.role in ('X','Y'):
                content = r.role=='X' if cond[-1]=='I' else r.role=='Y'
                expected = (0,1) if content else (int(cond[1]),)*2
                need((r.target,alt.target)==expected,'cross-history semantic check failed')

    def run(self, blocks):
        for b in blocks:
            self.block(b)
        manifest = self.root / 'materials_manifest.json'
        if manifest.is_file():
            source=json.loads(manifest.read_text(encoding='utf-8'))
            subset={k:v for k,v in source['files'].items() if k.partition('/')[0] in blocks}
            need(self.files==subset,'archived data hash or row count does not match')
        shared = set(self.canonical_train) & self.signatures
        need(not shared, ('shared exact reachable tree signatures between training/test',len(shared)))
        return dict(schema='acl-scope-v2-audit-1', passed=True, blocks=blocks, rows=self.n,
                    full_matrix=blocks==[f'{i:02d}' for i in range(1,9)],
                    signed_group_truths_sha256=self.group_commitment.hexdigest(),
                    files=self.files, checks=self.checks,
                    unique_source_families=len(self.origins),
                    effective_test_signatures=len(self.signatures),
                    cross_train_test_query_intersection=len(shared),
                    repeated_training_only_aliases=self.training_aliases,
                    constraints=['All serialized requests parsed independently from text.',
                                 'Targets verified bottom-up for all four candidate rules. Assigned targets and semantic roles checked.',
                                 'Ordered prompt bytes checked where required; actual tokenizer lengths and mask equality require backend gate.',
                                 'No reused named family, text, or graph across train/test. De-identified signatures preserve fact statuses and event attributes; logic templates intentionally shared.',
                                 'Semantic policy round-trip does not replace two independent human reviewers.',
                                 'Does not certify parameter learning, sampling independence, runtime, historical archives or real-world transfer.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--blocks',nargs='+',help='Diagnostic subset only, e.g. 01 02')
    args=parser.parse_args()
    a=Auditor(args.input)
    result = None
    try:
        blocks=[str(x).zfill(2) for x in args.blocks] if args.blocks else [f'{i:02d}' for i in range(1,9)]
        need(len(blocks)==len(set(blocks)) and set(blocks) <= {f'{i:02d}' for i in range(1,9)},'invalid block set')
        result = a.run(blocks)
        print('PASSED', result['rows'], 'rows;', len(blocks), 'blocks; full matrix:',result['full_matrix'])
    except Exception as exc:
        result=dict(passed=False,where=a.location,rows=a.n,exception=type(exc).__name__,reason=str(exc))
        print(encode(result))
        raise
    finally:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

