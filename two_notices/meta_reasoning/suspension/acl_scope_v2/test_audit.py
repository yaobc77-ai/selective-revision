"""Independent fixtures and counterexamples for protocol 02's data audit."""
import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .audit import (
    Auditor, SYMBOLIC, TRUTH, Violation, algorithm, decode, oracle,
    parse_policy, parsed_local, verify_role
)


def fixture():
    state = {
        'facts': [dict(id='f'+str(i),scope='s20',version=12,active=(i!=12))
                  for i in range(10,14)],
        'events': [dict(target='f10',scope='s20',version=13),
                   dict(target='f13',scope='s20',version=12)],
        'results': [
            dict(id='r10',groups=[['f10','f11'],['f12','f13']]),
            dict(id='r11',groups=[['f10','f12'],['f11','f13']]),
            dict(id='r12',groups=[['f11','f12'],['f13','f10']]),
            dict(id='r13',groups=[['f11','f10'],['f13','f12']]),
        ],
    }
    prompt = '\n'.join((*SYMBOLIC,
        'For this decision, set the member criterion to any. Keep the other criterion unchanged.',
        'State:',
        'Fact f10: active=true, scope=s20, version=12.',
        'Fact f11: active=true, scope=s20, version=12.',
        'Fact f12: active=false, scope=s20, version=12.',
        'Fact f13: active=true, scope=s20, version=12.',
        'Revoke f10: scope=s20, version=13.',
        'Revoke f13: scope=s20, version=12.',
        'Result r10: support groups [f10, f11] | [f12, f13].',
        'Result r11: support groups [f10, f12] | [f11, f13].',
        'Result r12: support groups [f11, f12] | [f13, f10].',
        'Result r13: support groups [f11, f10] | [f13, f12].',
        'Query: is result r10 valid?',
        'Your final answer must be exactly false or true.', 'Answer:'))
    return dict(id='adversarial',history='0100',block='01',prompt=prompt,target=0,panel='main',
                family='world',layer='2x2',condition='N1I',role='X',variant='',query='r10',
                state=state,algo='P',profile='test')


class IndependentAuditTests(unittest.TestCase):
    def test_ambiguous_text_depends_on_history(self):
        self.assertEqual(parsed_local('0100','I','any'), 'N1I')
        self.assertEqual(parsed_local('1000','I','any'), 'N0I')
        self.assertEqual(algorithm('0100','N1I'), 'P')
        self.assertEqual(algorithm('1000','N0I'), 'ANY')
        self.assertEqual(algorithm('0100','N1O'), 'Q')
        self.assertEqual(algorithm('1000','N1O'), 'P')

    def test_revoke_only_exact_pair(self):
        state,query,condition,_=decode(fixture())
        self.assertEqual((query,condition), ('r10','N1I'))
        x=oracle(state,query)
        self.assertEqual(x.values,TRUTH['X'])
        self.assertEqual(x.groups[2], (1,0))
        self.assertEqual(oracle(state,'r11').values,TRUTH['Y'])
        state['events'][1]['scope']='s21'
        self.assertEqual(oracle(state,query).values,TRUTH['K'])

    def test_malformed_graph_rejected(self):
        for bad in ([], [[]], [['missing']], [['r10']]):
            state=fixture()['state']
            state['results'][0]['groups']=bad
            with self.assertRaises(Violation):
                oracle(state,'r10')

    def test_inverted_policy_reference(self):
        policy = [
            'Use the standing policy for course review.',
            'An inactive submission is invalid. An active submission is valid unless its withdrawal notice matches both its scope and version.',
            'A portfolio may list a submission or another request. Use the same policy for every request, including those listed inside a portfolio.',
            'The first requirement specifies the number of qualifying portfolios needed to validate a request.',
            'The second requirement specifies the number of valid entries needed to qualify a portfolio.',
            'In this review, the latter of these two requirements now calls for at least one. The other stays in force.',
            'Submission f11 is active in scope s19 at version 11.',
            'In request r16, portfolio 1 lists f11.',
            'Under the current policy, is request r16 valid?']
        self.assertEqual(parse_policy(policy,'0100',False,'OI')[2], 'N1I')
        policy[5]=policy[5].replace('latter','former')
        self.assertEqual(parse_policy(policy,'0100',False,'OI')[2], 'N1O')
        with self.assertRaises(Violation):
            parse_policy(policy,'0100',False,'IO')

    def test_prompt_leak_and_metadata_drift(self):
        original=fixture()
        for new in ('Answer: false', 'Answer:\nBranch U'):
            with self.assertRaises(Violation):
                decode(dict(original,prompt=original['prompt'].replace('Answer:',new)))
        with self.assertRaises(Violation):
            decode(dict(original,query='r11'))
        with self.assertRaises(Violation):
            decode(dict(original,condition='N1O'))
        drift=copy.deepcopy(original)
        drift['state']['events'][1]['version']=11
        with self.assertRaises(Violation):
            decode(drift)

    def test_gold_mismatch_fails_before_summary(self):
        bad=fixture()
        bad['target']=1
        payload=io.BytesIO((json.dumps(bad)+'\n').encode())
        with patch.object(Path,'open',return_value=payload):
            with self.assertRaisesRegex(Violation,'incorrect target'):
                Auditor(Path('.')).read('01','0100','pre')

    def test_nested_needs_both_subgraphs(self):
        state=fixture()['state']
        state['facts'].extend([dict(id='f'+str(i),scope='s20',version=12,active=i in (20,21))
                               for i in range(20,24)])
        state['facts'].extend([dict(id='f30',scope='s20',version=12,active=False),
                               dict(id='f31',scope='s20',version=12,active=True)])
        state['results'].extend([
            dict(id='r20',groups=[['f20','f21'],['f22','f23']]),
            dict(id='r21',groups=[['f20','f22'],['f21','f23']]),
        ])
        root=dict(id='r30',groups=[])
        state['results'].insert(0,root)
        for role,a,b in (('X','r10','r20'),('Y','r11','r21'),('Z','r10','r21'),('K','r11','r20')):
            root['groups']=[[a,'f30'],[b,'f31']]
            result=oracle(state,'r30')
            self.assertEqual(result.values,TRUTH[role])
            verify_role(role,result,'main')
            with self.assertRaises(Violation):
                verify_role('Y' if role=='X' else 'X',result,'main')

    def test_counterexample_to_mixed_count(self):
        facts=[dict(id=str(i),active=i<6,scope='s14',version=11) for i in range(12)]
        graph=dict(facts=facts,events=[],results=[
            dict(id='k',groups=[['0','1','2'],['3','6','7'],['4','8','9'],['5','10','11']]),
            dict(id='z',groups=[['6','7','8'],['0','1','9'],['2','3','10'],['4','5','11']])])
        k,z=oracle(graph,'k'),oracle(graph,'z')
        self.assertEqual((k.truth_count,z.truth_count),(6,6))
        self.assertEqual(k.values,TRUTH['K'])
        self.assertEqual(z.values,TRUTH['Z'])


if __name__=='__main__':
    unittest.main()
