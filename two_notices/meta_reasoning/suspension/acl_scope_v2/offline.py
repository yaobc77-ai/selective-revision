"""Local and SCC CPU token checks for frozen V2 packets. No neural model imports."""
import argparse, hashlib, json, os, sys
from pathlib import Path
from functools import lru_cache
from . import __name__ as _package

NROWS = {'stage1':640,'U_train':1760,'D_train':1760,'pre':1248,'base':128,'U_eval':3904,'D_eval':3904}
def require(x, msg):
    if not x: raise ValueError(msg)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as s:
        for block in iter(lambda:s.read(8<<20),b''): h.update(block)
    return h.hexdigest()
def read(f):
    return json.loads(Path(f).read_text(encoding='utf8'))
def write(f,r):
    f=Path(f); f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_name(f.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(r,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')
    t.replace(f)
def fingerprint(txt): return hashlib.sha256(txt.encode('utf8')).hexdigest()
def rows(f):
    with Path(f).open(encoding='utf8') as s:
        for line in s: yield json.loads(line)
def pairs():
    return [f'{i:02d}/{h}' for i in range(1,9) for h in ('0100','1000')]
def local_tokenizer():
    root=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root/'tmp/common_task_cost_deps'))
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    m=root/'meta_reasoning/suspension/posttraining_pilot/verification/qwen38_20261022/model_metadata'
    class Local:
        raw=Tokenizer.from_file(str(m/'tokenizer.json'))
        template=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
                extensions=['jinja2.ext.loopcontrols']).from_string((m/'chat_template.jinja').read_text(encoding='utf8'))
        def encode(self,text,add_special_tokens=False):
            return self.raw.encode(text,add_special_tokens=add_special_tokens).ids
        def apply_chat_template(self,messages,**kw):
            return self.template.render(messages=messages,tools=None,add_vision_id=False,**kw)
    return Local()
def actual_tokenizer(cfg,out):
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    from ..rule_revision_composition_v3.common import digest
    m=cfg['model']
    options=dict(revision=m['revision'],local_files_only=True,cache_dir=os.environ['HF_HOME']+'/hub')
    t=AutoTokenizer.from_pretrained(m['model_id'],trust_remote_code=False,use_fast=True,**options)
    require(t.is_fast and digest(t.chat_template)==m['chat_template_hash'],'official tokenizer/template drift')
    def hf(name):return Path(hf_hub_download(m['model_id'],name,**options))
    shards={}
    for name in sorted(set(read(hf('model.safetensors.index.json'))['weight_map'].values())):
        f=hf(name); h=sha(f); require(f.resolve().name==h,'cached weight identity mismatch')
        shards[name]={'sha256':h,'bytes':f.stat().st_size}
    write(out/'assets.json',shards)
    return t

def check(data,cfg,out,actual=False,reference=None):
    from ..ordered_supervision_v1.tokens import layout
    out.mkdir(exist_ok=False,parents=True)
    tok=actual_tokenizer(cfg,out) if actual else local_tokenizer()
    @lru_cache(maxsize=26000)
    def tokens(prompt,answer):
        v=layout(tok,cfg,prompt,answer)
        require(v['supervised_tokens']==1 and v['prompt_labels']==v['EOS_labels']==0,'direct answer layout')
        return (v['prompt_tokens'],tuple(v['target_ids']),tuple(v['target_positions']),
                hashlib.sha256(json.dumps(v['input_ids'],separators=(',',':')).encode()).hexdigest())
    summaries={}
    for pair in pairs():
        files={}
        before=[]
        for name,n in NROWS.items():
            h=hashlib.sha256(); lengths=[];seen=set()
            train=name in ('stage1','U_train','D_train')
            for i,r in enumerate(rows(data/pair/(name+'.jsonl'))):
                require(r['id'] not in seen,'duplicate id');seen.add(r['id'])
                ans=('false','true')[r['target']] if train else 'false'
                v=tokens(r['prompt'],ans)
                if name=='U_train':before.append(v)
                if name=='D_train':
                    require(v[:3]==before[i][:3],f'paired length/loss marker {pair} {i} {v[:3]} vs {before[i][:3]}')
                    require((v[3]!=before[i][3])==(r['panel']=='swap'),f'swap position mismatch {pair} {i}')
                h.update(json.dumps([r['id'],fingerprint(r['prompt']),v],separators=(',',':')).encode())
                lengths.append(v[0])
            require(len(lengths)==n, f'{pair} {name} row count')
            files[name]=dict(rows=n,min=min(lengths),max=max(lengths),token_bindings=h.hexdigest())
        if reference:require(files==read(reference/(pair+'.json')), 'pinned tokenizer mismatch '+pair)
        summaries[pair]=files;write(out/(pair+'.json'),files)
        print('PASS',pair,max(k['max'] for k in files.values()),flush=True)
    write(out/'status.json',dict(passed=True,pairs=len(summaries),rows=sum(NROWS.values())*len(summaries),
         max_tokens=max(v['max'] for k in summaries.values() for v in k.values()),
         implementation='actual HF offline' if actual else 'local raw tokenizers + official template',models=0))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('data','cfg','out'): a.add_argument('--'+key,type=Path,required=True)
    a.add_argument('--reference',type=Path)
    args=a.parse_args()
    check(args.data,read(args.cfg),args.out,bool(args.reference),args.reference)
