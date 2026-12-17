"""Check the paired, two-notice and readout results with the portable records."""
import csv, io, json, itertools, statistics, hashlib, re
from zipfile import ZipFile
from pathlib import Path
from collections import Counter,defaultdict
where=Path(__file__).resolve().parent
runs=[(h,t,s)for h in ['0100','1000']for t in ['direct','cot'] for s in [42,43,44]]
arms=['noB','B']
def rid(h,t,s,arm):return f'symbolic_{h}_{t}_{arm}_seed{s}'
ids=[rid(h,t,s,a) for h,t,s in runs for a in arms]
contexts=['B0','N0','N1','FNEW']
roles=['affected','residual','stable_true','stable_false']
positions=list(itertools.product(contexts,roles))
tt=[format(i,'04b')for i in range(16)]
cands=['ignore','correct','wrong_clause','both']
def truth(h,x):
    g=[list(map(int,x[:2])),list(map(int,x[2:]))]
    val=[int(cross(within(a)for a in g))for within,cross in [(any,any),(all,any),(any,all),(all,all)]]
    return ''.join(map(str,val if h=='1000'else val[::-1]))
def split(h,x,y):return list(zip(truth(h,x),truth(h,y)))
xy=('1100','1010')
separators=[p for p in itertools.combinations(tt,2) if len(set(split('1000',*p)))==4]
assert len(separators)==8 and all(len(set(split('0100',*p)))==4 for p in separators)
assert set(map(frozenset,separators))=={frozenset((u,v))for u in ('1100','0011')for v in ('1010','1001','0110','0101')}
def encode(tab):
    out=io.StringIO();w=csv.writer(out,lineterminator='\n');w.writerows(tab)
    return out.getvalue()
def summarize(files):
    lines=lambda k:list(csv.reader(io.StringIO(files[k])))[1:]
    pairs=defaultdict(dict);sm=lines('small.csv')
    for p,f,g,n,b in lines('graphs.csv'):
        assert f not in pairs[p] and all(len(q)==17 and q[0]=='b' for q in [g,n,b])
        assert set(g[1:])=={'0','1'} and set(n[1:]+b[1:])<=set('01x')
        pairs[p][f]=[[int(u==v) for u,v in zip(g[1:],q[1:])]for q in [n,b]]
    assert len(pairs)==12 and all(len(f)==64 for f in pairs.values())
    assert len(sm)==24 and [w[0]for w in sm]==ids
    X=positions.index(('N1','affected'));Y=positions.index(('N1','residual'))
    assert X==8 and Y==9
    metrics=['boundary','should_change','local_joint','all16_joint','min_cell','local_pass','full_pass']
    tab=[['pair']+[n+'_'+a for n in metrics for a in arms]+['boundary_delta','should_change_delta','local_joint_delta','all16_joint_delta']]
    sums=Counter();deltas=[];both=[];full=[];moves=Counter()
    for p,cases in pairs.items():
        cols=[]
        for i in range(2):
            data=[r[i]for r in cases.values()]
            by=[sum(s) for s in zip(*data)]
            item=[by[Y],by[X],sum(e[X]*e[Y]for e in data),sum(all(e)for e in data),min(by),int(min(by[X],by[Y])>=61),int(min(by)>=61)]
            sums.update({(i,n):z for n,z in zip(metrics,item)})
            cols.append(item)
            if item[5]:both.append(item[2])
            if item[6]:full.append(item[3])
        ds=[u-v for u,v in zip(cols[1][:4],cols[0][:4])]
        deltas.append(ds)
        tab.append([p]+[x for r in zip(*cols) for x in r]+ds)
        for a,b in cases.values():
            moves[(a[X],b[X],a[Y],b[Y])]+=1
    assert sorted(both)==[58,60,61,62,62,63,63] and sorted(full)==[58,59,61,63]
    totals=[[sums[i,k]for k in metrics[:4]+metrics[5:]]for i in range(2)]
    assert totals==[[65,757,63,51,0,0],[677,704,619,552,7,4]],totals
    assert [sum(d[j]>0 for d in deltas)for j in range(4)]==[11,1,11,10]
    assert [sum(d[j]<0 for d in deltas)for j in range(4)]==[1,6,1,2]
    assert len([1 for d in deltas if d[0]>0 and d[1]<0 and d[2]>0])==6
    assert [statistics.median(d[i]for d in deltas)for i in (0,1)]==[56,-1]
    assert sum(v for (a,b,c,d),v in moves.items()if a and not b)==62
    assert sum(v for (a,b,c,d),v in moves.items()if not a and b)==9
    assert moves[1,0,0,1]==48 and moves[1,1,0,1]==562
    assert files['graphs.csv'].count('x')==2
    detail=[['model','X_1100','Y_1010','compatible_on_two','agree_out_of_16','disagree_inputs','distinct_answers','correct_out_of_16']]
    for name,g,output in sm:
        h=name.split('_')[1]
        pred=dict(zip(tt,output[1:])); assert set(pred.values())<=set('01')
        match=lambda u,v:split(h,u,v).index((pred[u],pred[v]))
        k=match(*xy)
        assert all(match(*q)==k for q in separators)
        wrong=[x for x in tt if pred[x]!=truth(h,x)[k]]
        detail.append([name,*[pred[x]for x in xy],cands[k],16-len(wrong),' '.join('b'+x for x in wrong)or '-',len(set(pred.values())),sum(pred[x]==truth(h,x)[1]for x in tt)])
    assert Counter(r[3] for r in detail[1:] if '_noB_' in r[0])=={'both':12}
    assert Counter(r[3] for r in detail[1:] if '_B_' in r[0])=={'both':1,'ignore':1,'correct':10}
    assert sorted(row[5]for row in detail[1:] if row[4]!=16)==['b0010','b1111']
    trans=[['noB_change_ok','B_change_ok','noB_boundary_ok','B_boundary_ok','n']]+[list(k)+[moves[k]]for k in itertools.product([0,1],repeat=4)]
    print('Verified 24,576 main responses plus 384 local truth-table responses.')
    print('Boundary, required change, local joint, all 16, local pass, full pass:',totals)
    print('Joint counts for originally passing models:',sorted(both),sorted(full))
    print('Falsified two-item fits:',[q for q in detail[1:] if q[4]!=16])
    return {'pairs.csv':encode(tab),'two_items.csv':encode(detail),'transitions.csv':encode(trans)}
def main():
    if not __debug__:raise RuntimeError('Use ordinary Python, without -O.')
    files={k:(where/k).read_text(encoding='utf8') for k in ['graphs.csv','small.csv']}
    for name,value in summarize(files).items():
        assert value==(where/name).read_text(encoding='utf8'),name

def check_paper():
    def rows(n):
        with (where/n).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
    def obj(n):return json.loads((where/n).read_text(encoding='utf-8-sig'))
    endpoints={r['run_id']:r for r in rows('main_runs.csv')}
    assert len(endpoints)==36
    group_check={}; counts=Counter(); paired_train={}; all_graphs={}; t2=[]
    tests={}; N0=[]; err=Counter()
    with ZipFile(where/'main_study.zip') as z:
        data=lambda k:[json.loads(line)for line in z.read(k+'.jsonl').splitlines()]
        def graphs(k):return {a['id']:a for a in data('graphs/'+k)}
        tr,te=graphs('training'),graphs('confirmation')
        assert len(tr)==512 and len(te)==64 and len({g['structure_fingerprint']for g in [*tr.values(),*te.values()]})==576
        prompts=json.loads(z.read('prompts.json'))
        assert all(hashlib.sha256(json.dumps(v,ensure_ascii=False).encode()).hexdigest()==k for k,v in prompts.items())
        for name,run in endpoints.items():
            arm=name.split('_')[-2]
            train=data('train/'+name)
            assert len(train)==2400 and all(Counter(q['condition'] for q in train[i:i+4])=={'B0':1,'N0':1,'N1':2}for i in range(0,2400,4))
            assert all(q['family_id']in tr and q['prompt_sha256']in prompts for q in train)
            if name in ids:
                key=name.replace('_noB_','_B_')
                paired_train.setdefault(key,{})[arm]=train
            test=data('eval/'+name)
            unit=20 if name.startswith('business') else 64
            scores=Counter();small={};main={};hist=name.split('_')[1]
            n0=[]; gs={}
            for q in test:
                assert q['prompt_sha256']in prompts
                ok=q['parsed']['status']=='complete'
                v=q['parsed']['prediction'] if ok else 'x'
                if ok:
                    m=re.search(r'(?:Final:\s*|^)(false|true)(?:\s|$)',q['response'])
                    assert m and int(m[1]=='true')==v
                else:err[name]+=1
                c,a,k=q['condition'],q['family_id'],q['role']
                if q['panel']!='main':
                    if c=='N1':small[a.removeprefix('truth')]=str(v)
                    continue
                assert a in te
                scores[c,k]+=int(v==q['target'])
                main[a,c,k]=(q['target'],v)
                if c=='N0'and name in ids and arm=='B':
                    lab=te[a]['labels'];alt={'0100':'0000','1000':'1100'}[hist]  # restate within, invert across
                    n0.append((v==q['target'],q['target']!=lab[alt][q['query_id']]))
                if c=='N1' and k=='residual'and name in ids and '_cot_'in name:
                    gs[a]=(ok and q['parsed']['group_predictions']==q['reference_group_truths'],v==q['target'])
            if n0:N0+=n0
            if gs:group_check[name]=gs
            assert len(main)==16*unit and len(small)==16
            if name in ids:tests[name]=(main,small)
            if '_ans_first_' in name:t2.append((name,scores['N1','residual'],scores['N1','affected']))
            passed=min(scores.values())>=(19 if unit==20 else 61)
            assert int(run['passed_95'])==int(passed)
            counts[run['block'],hist,run['recipe']]+=int(passed)
        assert len(paired_train)==12
        for ab in paired_train.values():
            seen=set()
            for a,b in zip(ab['noB'],ab['B']):
                assert all(a[k]==b[k] for k in ('step','slot','family_id','condition','old_target','new_target','target'))
                if a['query_id']!=b['query_id']:
                    assert b['condition']=='N1' and b['role']=='residual' and a['role']in ('stable_true','stable_false')
                    assert b['family_id'] not in seen
                    seen.add(b['family_id'])
            assert seen==set(tr)
    assert sum(err.values())==2 and max(counts.values())<3
    assert sum(v for (k,h,r),v in counts.items() if k=='business')==4
    for row in rows('graphs.csv'):
        h,t,s=row['pair'].split('_')
        for arm in arms:
            a=tests[rid(h,t,s,arm)][0]
            assert 'b'+''.join(str(a[row['graph'],*p][1])for p in positions)==row[arm]
            assert 'b'+''.join(str(a[row['graph'],*p][0])for p in positions)==row['gold']
    for row in rows('small.csv'):
        assert 'b'+''.join(tests[row['model']][1][k]for k in tt)==row['response']
    assert [(a,b)for _,a,b in sorted(t2)]==[(63,59),(63,62),(60,64),(64,48),(64,60),(64,64)]
    common=[]
    for m in group_check:
        if '_noB_'in m:
            x,y=group_check[m],group_check[m.replace('_noB_','_B_')]
            common.extend((x[k][1],y[k][1])for k in x if x[k][0]and y[k][0])
    assert (len(common),sum(not u for u,v in common),sum(not v for u,v in common))==(181,175,0)
    assert (len(N0),sum(a for a,b in N0),sum(b for a,b in N0),sum(a and b for a,b in N0))==(3072,3005,366,366)
    print('Main study: 36 runs, 512 paired substitutions per pair, Table 2, shared groups and restatements verified.')
    blocks=rows('two_notice_blocks.csv')
    assert len(blocks)==8
    assert [sum(int(r[k])for r in blocks)for k in ['U_0100','D_0100','U_1000','D_1000']]==[0,5,3,2]
    assert not any(all(int(r['D_'+h])>int(r['U_'+h])for h in ('0100','1000')) for r in blocks)
    fit=[q for q in rows('two_notice_training_probes.csv')if q['arm']=='D'and q['kind']=='swap'and q['condition']in ('N1I','N1O')]
    groups=defaultdict(list)
    for q in fit:groups[tuple(q[k]for k in ('block','history','family','query'))].append(q)
    assert len(fit)==1024 and sum(q['pred']==q['target']for q in fit)==503 and len(groups)==512
    assert all({q['target']for q in g}=={'0','1'}for g in groups.values())
    assert sum(g[0]['pred']==g[1]['pred']for g in groups.values())==439
    scope=rows('two_notice_constants.csv')
    assert len(scope)==32 and sum(int(r['subset_constant'])for r in scope)==13
    for key,res in [('full_XY_joint',[1,9]),('local_XY_joint',[3,7])]:
        assert [sum(int(r[key].split('/')[0]) for r in rows('two_notice_endpoints.csv')if r['endpoint'].endswith('/'+arm))for arm in ['U','D']]==res
    print('Follow-up: Table 7, four-answer totals, subset constants and training-prompt check verified.')
    p=obj('local_plan.json');a=obj('readout_record.json')
    base={(g, r['family_id'], r['query_id']):r['discriminating'] for g,v in p['base_items'].items() for r in v}
    untrained=[r for r in rows('generations.csv') if r['stage']=='base']
    assert len(base)==len(untrained)==70
    assert set(base)=={(r['group'],r['family_id'],r['query_id']) for r in untrained}
    diagnostic=[r for r in untrained if base[r['group'],r['family_id'],r['query_id']]]
    assert len(diagnostic)==31 and sum(r['status']=='truncated' and r['output_tokens']=='3072' for r in diagnostic)==28
    assert [r['seed'] for r in a['plan']]==[23,37,11]and [len(r['units'])for r in a['plan']]==[20]*3
    assert sum(v=='passed'for v in a['stage1'].values())==9
    assert all(a['stage1'][f'rule{rule}_seed23']=='not_passed'for rule in ['1000','1100'])
    scores={(q['run_id'],q['request_id']):int(float(q['logits_true'])>=float(q['logits_false']))for q in rows('scores.csv')if q['state']=='terminal'and q['status']=='ok'}
    G={(q['run_id'],q['stage'],q['family_id'],q['query_id']):q for q in rows('generations.csv')if q['stage'] in ('stage1','stage2')}
    matched=set();original=defaultdict(list)
    for code,rl in zip(['0000','0100','1000','1100'],['ALL/ANY','ALL/ALL','ANY/ANY','ANY/ALL']):
        old=rl.split('/')[0].lower();new='any' if old=='all'else 'all'
        for seed in p['seed_order']:
            tag=f'rule{code}_seed{seed}'
            if a['stage1'][tag]!='passed':continue
            for r in p['items'][code]:
                x,y=r['family_id'],r['query_id']
                u,v=[G[tag,k,x,y]for k in ('stage1','stage2')]
                f,g=[scores[tag,'score:state_'+k+':'+x+':'+y]for k in (old,new)]
                eligible=str(int(str(f)==u['target']==u['prediction']and u['status']=='ok'))
                k='should-change'if u['target']!=v['target']else ('boundary'if code in ('0100','1000')and r['other_b_real']!=r['target_real']else 'ordinary')
                val='unfinished'if v['status']=='truncated'else v['prediction']
                matched.add((rl,str(seed),x,y,k,v['target'],str(g),val,eligible))
                if code in ['1100','1000'] and any(q['item_class']=='key'and (q['family_id'],q['query_id'])==(x,y)for q in p['items']['1100']):
                    original[code].append((val==v['target'],val=='unfinished',seed))
    assert len(matched)==310 and matched==set(tuple(r.values()) for r in rows('table8_same_questions.csv'))
    for name,expected in [('ANY/ALL',[44,1,28,11,0,0,0,0]),('ALL/ALL',[27,1,23,0,27,27,7,4]),('ANY/ANY',[16,0,3,0,44,44,42,0]),('ALL/ANY',[23,1,0,0,0,0,0,0])]:
        vals=[]
        for k in ['should-change','boundary']:
            sub=[r for r in matched if r[0]==name and r[4]==k and r[8]=='1']
            vals.extend([len(sub),sum(r[5]==r[6]for r in sub),sum(r[5]==r[7]for r in sub),sum(r[7]=='unfinished'for r in sub)])
        assert vals==expected,(name,vals)
    assert [(len(original[k]),sum(q[0]for q in original[k]),sum(q[1]for q in original[k]))for k in ['1100','1000']]==[(40,25,11),(40,38,0)]
    assert sum(v and s==37 for _,v,s in original['1100'])==10
    vc=obj('steps.json')['validation'];ic=vc['by_kind']['intermediate_result']
    assert [vc['passed'],vc['texts'],ic['agree'],ic['program_claims'],ic['reader_claims']]==[True,24,62,63,84]
    for mode,qty in [('R0',97),('R2',254)]:
        raw=[r for r in rows('full_base.csv') if r['mode']==mode]
        assert len(raw)==256 and sum(r['strict_prediction']==r['target'] for r in raw)==qty
    print('Readouts: Table 8, eligibility, registered sample, extraction coverage and full-rule baseline verified.')

if __name__=='__main__':
    main()
    check_paper()
