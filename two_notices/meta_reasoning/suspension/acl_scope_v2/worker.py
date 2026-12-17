"""SCC worker. One native allocation owns one matched pair, including its shared origin."""
import argparse, hashlib, json, os, random, signal, sys, time
from pathlib import Path
from .offline import require, sha, rows, read, write, pairs, fingerprint, NROWS

def source_check(root, expected, pair):
    require(pair in pairs() and sha(root/'manifest.json')==expected,'bad packet/trajectory')
    m=read(root/'manifest.json')
    for k,v in m.items():
        if not k.startswith('data/') or k.startswith('data/'+pair+'/'):
            require(sha(root/k)==v,'source changed '+k)
    return m

def restore_common(backend, saved, folder):
    t=backend.torch
    backend.load_adapter(folder/'step160.pt',fingerprint=saved['fingerprint'],sha256=saved['sha256'])
    opt=folder/'state160.pt'
    require(sha(opt)==saved['state_sha256'],'optimizer/RNG artifact drift')
    state=t.load(opt,weights_only=True,map_location='cpu')
    backend.optimizer.load_state_dict(state['optimizer'])
    require(len(backend.optimizer.state)==len(backend.lora),'partial optimizer state')
    for pid,p in zip(state['optimizer']['param_groups'][0]['params'],backend.optimizer.param_groups[0]['params']):
        orig=state['optimizer']['state'][pid]
        now=backend.optimizer.state[p]
        require(set(orig)==set(now) and int(now['step'].item())==160,'optimizer step differs')
        for k,v in orig.items():
            require(t.equal(v,now[k].detach().cpu()),'optimizer moment differs '+k)
    require(backend.optimizer.param_groups[0]['lr']==1e-4,'learning rate differs')
    random.setstate(state['random']);t.set_rng_state(state['cpu_rng']);t.cuda.set_rng_state_all(state['gpu_rng'])
    require(random.getstate()==state['random'] and t.equal(t.get_rng_state(),state['cpu_rng']) and
            all(t.equal(a,b) for a,b in zip(t.cuda.get_rng_state_all(),state['gpu_rng'])),'RNG restore failed')
    return dict(adapter=saved['fingerprint'],optimizer=saved['state_sha256'],step=160,
                optimizer_verified=True,rng_verified=True)

def save_common(w,folder):
    b=w.backend;t=b.torch
    saved=w.save(folder/'step160.pt')
    data=dict(optimizer=b.optimizer.state_dict(),random=random.getstate(),
              cpu_rng=t.get_rng_state(),gpu_rng=t.cuda.get_rng_state_all())
    with (folder/'state160.pt').open('xb') as f:
        t.save(data,f);f.flush();os.fsync(f.fileno())
    saved['state_sha256']=sha(folder/'state160.pt')
    write(folder/'step160.json',saved)
    return saved

def run(root,pair,expected,check_only=False):
    source_check(root,expected,pair)
    cfg=read(root/'backend.json')
    protocol=read(root/'protocol.json')
    seed=protocol['jobs'][pair]['seed']
    allrows={k:list(rows(root/'data'/pair/(k+'.jsonl'))) for k in NROWS}
    for k,rr in allrows.items():
        require(len(rr)==NROWS[k] and len({r['id'] for r in rr})==len(rr),'row count/ID')
        for r in rr:
            if k=='stage1' or k.endswith('_train'):
                require(r['target'] in (0,1),'training target')
                r['structured_target']=('false','true')[r['target']]
            else:
                require(set(r)=={'id','prompt'},'no gold supplied to evaluation runtime')
            r['prompt_sha256']=fingerprint(r['prompt'])
    if check_only:
        print('source and row controls passed',pair);return
    require(read(root/'hf/status.json')['passed'] and read(root/'hf/bound.json')['manifest']==expected,'unbound CPU token checks')
    identity=read(root/'attempts'/pair.replace('/','_')/'attempt.json')
    require(identity['status']=='submitted' and identity['manifest_sha256']==expected and
            identity['job_id']==os.environ['JOB_ID'],'scheduler binding failed')
    out=root/'runs'/pair;out.mkdir(exist_ok=False,parents=True)
    results=root/'predictions'/pair;results.mkdir(parents=True,exist_ok=False)
    state=dict(pair=pair,job_id=os.environ['JOB_ID'],status='loading',manifest=expected,
        seed=seed,training_steps=0,answers=0,started=time.time(),stages={})
    def update(**extra):
        state.update(extra);write(out/'state.json',state)
    update()
    try:
        from ..robustness_expansion_v1.train import scheduler_gate,verify_runtime_versions
        from ..robustness_expansion_v1.gpu_engineering import device_record
        from ..ordered_supervision_v1.backend import OrderedBackend,engineering
        gate=scheduler_gate(out/'native_gate',protocol['max_seconds'])
        end=time.monotonic()+gate['remaining_seconds']-120
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('native wall-time guard')))
        signal.alarm(max(1,int(gate['remaining_seconds'])-60))
        versions=verify_runtime_versions()
        import torch
        dev=device_record(torch)
        write(out/'runtime.json',dict(versions=versions,device=dev))
        w=OrderedBackend(cfg);b=w.backend
        trainrows=allrows['stage1']+allrows['U_train']+allrows['D_train']
        info=dict(seed=seed,label_encoding={'boolean_to_answer':{'0':'false','1':'true'}},
                  recipe='direct_B',batches=[trainrows[i:i+4] for i in range(0,len(trainrows),4)])
        require(len(info['batches'])==1040,'training count')
        erows=[row for k in ['base','pre','U_eval','D_eval'] for row in allrows[k]]
        require(len(erows)==9184,'eval count')
        # The packaged copy of the prior backend is restricted to direct output.
        # Its engineering forecast uses all 1040 updates and all 9184 generations.
        receipt=engineering(dict(run=info,evaluation_requests=erows,loss='direct/mean_tokens_per_question'),w,out,end)
        start=w.start_run(info)
        require(start['fingerprint']==receipt['initial_fingerprint'] and w.base_unchanged(),'initialization mismatch')
        write(out/'init.json',start)
        def train(name,first):
            update(status='train_'+name)
            path=out/(name+'.jsonl')
            with path.open('x',encoding='utf8') as fp:
                rr=allrows[name]
                for i in range(0,len(rr),4):
                    require(time.monotonic()+120<end,'native time guard')
                    step=first+i//4; batch=rr[i:i+4]
                    t=time.monotonic();v=w.train_batch(batch,step=step)
                    require(v['optimizer_updates']==1 and v['prompt_labels']==0,'loss boundary')
                    rec={'step':step,'ids':[r['id'] for r in batch],'elapsed':time.monotonic()-t,**v}
                    fp.write(json.dumps(rec,allow_nan=False)+'\n')
                    state['training_steps']+=1
                    if step%20==0:fp.flush();update(step=step)
            state['stages'][name]=sha(path)
        def evaluate(name):
            update(status='eval_'+name)
            path=results/(name+'.jsonl')
            rr=allrows[name]
            with path.open('x',encoding='utf8') as fp:
                for i in range(0,len(rr),4):
                    require(time.monotonic()+40<end,'native eval time guard')
                    batch=rr[i:i+4]; yy=w.generate([x['prompt'] for x in batch],'direct_B')
                    require(len(yy)==len(batch),'generation count')
                    for x,y in zip(batch,yy):
                        rec=dict(id=x['id'],prompt_sha256=x['prompt_sha256'],text=y['raw_response'],
                            prediction=y['parsed'].get('prediction'),**y)
                        fp.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
                    state['answers']+=len(yy)
                    if i%128==0:fp.flush();update()
            state['stages'][name]=sha(path)
        with b.model.disable_adapter():
            evaluate('base')
        require(w.start_run(info)['fingerprint']==start['fingerprint'],'base pass changed initialization')
        train('stage1',1)
        initial=save_common(w,out)
        require(initial['fingerprint']!=start['fingerprint'] and w.base_unchanged(),'failed to learn')
        evaluate('pre')
        order=protocol['jobs'][pair]['order']
        for arm in order:
            verified=restore_common(b,initial,out)
            write(out/(arm+'_restored.json'),verified)
            train(arm+'_train',161)
            final=w.save(out/(arm+'_step600.pt'))
            require(final['fingerprint']!=initial['fingerprint'] and w.base_unchanged(),'learning/base guard failed')
            write(out/(arm+'_step600.json'),final)
            evaluate(arm+'_eval')
            require(b.fingerprint()==final['fingerprint'] and w.base_unchanged(),'evaluation changed model')
        require(state['training_steps']==1040 and state['answers']==9184 and
                set(state['stages'])==set(NROWS),'incomplete run')
        update(status='complete',finished=time.time(),peak_bytes=torch.cuda.max_memory_allocated(),
               base_unchanged=True,order=order)
        print('PAIR_COMPLETE',pair,flush=True)
    except BaseException as e:
        update(status='incomplete',error=f'{type(e).__name__}: {e}',finished=time.time())
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path);parser.add_argument('pair');parser.add_argument('manifest')
    parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args();run(a.root.resolve(),a.pair,a.manifest,a.check_only)
