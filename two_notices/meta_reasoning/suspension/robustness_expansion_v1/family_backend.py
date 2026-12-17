"""Pinned dense BF16 LoRA backends for the two registered external families.

The answer boundary follows each official assistant template. In particular,
Mistral's answer starts with a space, whose token differs from bare 'true'.
Nothing in this module downloads weights or runs without a native allocation.
"""
import hashlib
import inspect
import math
import os
from pathlib import Path
import time

from .engine import QwenAdapterBackend
from ..rule_revision_composition_v3.backend import Backend
from ..rule_revision_composition_v3.common import digest

FAMILIES = {
    'mistral7b': {'model_id':'mistralai/Mistral-7B-Instruct-v0.3',
        'revision':'c170c708c41dac9275d15a8fff4eca08d52bab71',
        'model_type':'mistral','parameters':7248023552,'answer_prefix':' ',
        'answer_token_ids':{'false':2109,'true':1900},'context':32768},
    'olmo7b': {'model_id':'allenai/OLMo-2-1124-7B-Instruct',
        'revision':'470b1fba1ae01581f270116362ee4aa1b97f4c84',
        'model_type':'olmo2','parameters':7298617344,'answer_prefix':'',
        'answer_token_ids':{'false':3934,'true':1904},'context':4096},
}
TARGET_MODULES = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']


def validate_config(config):
    cfg = config['model']
    key = cfg.get('family_key')
    if key not in FAMILIES:
        raise ValueError('unregistered external model family')
    family = FAMILIES[key]
    expected = {'architecture_family':'hf_causal_lm','model_id':family['model_id'],
        'revision':family['revision'],'tokenizer_revision':family['revision'],
        'expected_model_type':family['model_type'],'expected_text_parameters':family['parameters'],
        'expected_text_layers':32,'compute_dtype':'bfloat16','load_in_4bit':False,
        'lora_rank':16,'lora_alpha':32,'lora_dropout':0.,'lora_target_modules':TARGET_MODULES,
        'local_files_only':True,'trust_remote_code':False,'gradient_checkpointing':True,
        'chat_template_kwargs':{},'attn_implementation':'sdpa',
        'answer_prefix':family['answer_prefix'],'answer_token_ids':family['answer_token_ids']}
    if any(cfg.get(k) != v for k,v in expected.items()):
        raise ValueError('external family recipe differs from the registered configuration')
    if (len(cfg.get('chat_template_hash','')) != 64 or len(cfg.get('tokenizer_json_sha256','')) != 64
            or config['menu']['max_input_tokens'] > 3000
            or config['menu']['max_sequence_tokens'] != family['context']
            or config['optimizer'] != {'weight_decay':0.,'max_grad_norm':1.}):
        raise ValueError('external family tokenizer, length or optimizer binding differs')
    return cfg


def render(tokenizer,prompt):
    if not isinstance(prompt,str) or not prompt:
        raise ValueError('nonempty user prompt required')
    return tokenizer.apply_chat_template([{'role':'user','content':prompt}],
        tokenize=False,add_generation_prompt=True)


def check_boundary(tokenizer,cfg,prompt,word):
    if word not in cfg['answer_token_ids']:
        raise ValueError('unregistered answer word')
    prefix = render(tokenizer,prompt)
    full = tokenizer.apply_chat_template(
        [{'role':'user','content':prompt},{'role':'assistant','content':word}],
        tokenize=False,add_generation_prompt=False)
    answer = cfg['answer_prefix']+word
    if full != prefix+answer+tokenizer.eos_token:
        raise ValueError('official assistant template changed its answer boundary')
    ids = tokenizer.encode(prefix,add_special_tokens=False)
    joined = tokenizer.encode(prefix+answer,add_special_tokens=False)
    if joined != ids+[cfg['answer_token_ids'][word]]:
        raise ValueError('answer is not the registered single boundary token')
    return ids


class FamilyLowLevel(Backend):
    """Reuse the tested loss/checkpoint operations with an explicit new loader."""
    def __init__(self,model,tokenizer,config):
        import torch
        cfg = validate_config(config)
        self.torch,self.model,self.tokenizer,self.config = torch,model,tokenizer,config
        base = model.get_base_model()
        self.backbone,self.head = base.model,base.get_output_embeddings()
        self.autocast = lambda:torch.autocast(device_type='cuda',dtype=torch.bfloat16)
        self.max_grad_norm,self.weight_decay = 1.,0.
        self.kw = {}
        self.pad,self.eos,self.bos = cfg['pad_token_id'],cfg['eos_token_ids'],cfg['bos_token_id']
        self.max_input_tokens = config['menu']['max_input_tokens']
        self.max_sequence_tokens = config['menu']['max_sequence_tokens']
        self.lora = sorted((n,p) for n,p in model.named_parameters() if 'lora_' in n)
        if not self.lora or any('lora_A' not in n and 'lora_B' not in n for n,_ in self.lora):
            raise ValueError('missing or unsupported LoRA parameters')
        for name,param in model.named_parameters():
            param.requires_grad_('lora_' in name)
            if param.is_meta or param.device.type != 'cuda':
                raise ValueError('all model parameters must be materialized on the assigned GPU')
            if 'lora_' not in name and param.dtype != torch.bfloat16:
                raise ValueError('external family base weights must remain BF16')
        if any(isinstance(m,torch.nn.Dropout) and m.p != 0 for m in model.modules()):
            raise ValueError('nonzero dropout violates the matched experiment')
        self.frozen_versions = {n:p._version for n,p in model.named_parameters() if 'lora_' not in n}
        self.false_id,self.true_id = self.word_id('false'),self.word_id('true')
        self.generation_keeps_last_logit = 'logits_to_keep' in inspect.signature(base.forward).parameters
        if not self.generation_keeps_last_logit:
            raise ValueError('runtime lacks the required last-token-only standard forward')
        self.optimizer = None
        self.reset_adapter(0)

    @classmethod
    def from_config(cls,config):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from peft import LoraConfig,get_peft_model
        from huggingface_hub import hf_hub_download
        cfg = validate_config(config)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise PermissionError('registered BF16 GPU execution required')
        kwargs = {'revision':cfg['revision'],'local_files_only':True,'trust_remote_code':False}
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'],use_fast=True,**kwargs)
        token_path = hf_hub_download(cfg['model_id'],'tokenizer.json',revision=cfg['revision'],local_files_only=True)
        with open(token_path,'rb') as handle:
            token_hash = hashlib.sha256(handle.read()).hexdigest()
        if not tokenizer.is_fast or digest(tokenizer.chat_template) != cfg['chat_template_hash'] or token_hash != cfg['tokenizer_json_sha256']:
            raise ValueError('downloaded tokenizer or official chat template changed')
        if tokenizer.pad_token_id is None:tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'right'
        if (tokenizer.pad_token_id != cfg['pad_token_id'] or tokenizer.eos_token_id not in cfg['eos_token_ids']
                or tokenizer.bos_token_id != cfg['bos_token_id']):
            raise ValueError('special tokenizer tokens differ from frozen assets')
        for word in cfg['answer_token_ids']:
            check_boundary(tokenizer,cfg,'Reply with exactly one word.\nAnswer:',word)
        model,info = AutoModelForCausalLM.from_pretrained(cfg['model_id'],dtype=torch.bfloat16,
            device_map={'':'cuda:0'},attn_implementation='sdpa',output_loading_info=True,**kwargs)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs','conversion_errors')):
            raise ValueError('model weight loading reported incomplete or extra tensors')
        if (model.config.model_type != cfg['expected_model_type']
                or len(model.model.layers) != cfg['expected_text_layers']
                or sum(p.numel() for p in model.parameters()) != cfg['expected_text_parameters']):
            raise ValueError('base architecture or parameter inventory differs')
        found = {name.rsplit('.',1)[-1] for name,module in model.named_modules() if isinstance(module,torch.nn.Linear)}
        if not set(TARGET_MODULES).issubset(found):
            raise ValueError('registered projection targets are missing')
        model.requires_grad_(False)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
            target_modules=TARGET_MODULES,bias='none',task_type='CAUSAL_LM'))
        model.config.use_cache = False
        return cls(model,tokenizer,config)

    def _render(self,prompt,mode='R0'):
        if mode != 'R0':raise ValueError('external-family native thinking is not registered')
        return render(self.tokenizer,prompt)

    def word_id(self,word):
        cfg = self.config['model']
        check_boundary(self.tokenizer,cfg,'Reply with exactly one word.\nAnswer:',word)
        return cfg['answer_token_ids'][word]


class FamilyAdapterBackend(QwenAdapterBackend):
    def __init__(self,config):
        if not os.environ.get('JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise PermissionError('native BU SCC allocation required before model loading')
        self.backend = FamilyLowLevel.from_config(config)
        self.encoding = None

    def check_boundaries(self,package):
        b = self.backend
        texts = {r['prompt'] for batch in package['run']['batches'] for r in batch}
        texts.update(r['prompt'] for r in package['evaluation_requests'])
        for prompt in texts:
            for label in self.encoding.values():
                ids = check_boundary(b.tokenizer,b.config['model'],prompt,label)
                b._validate_batch([ids])

    def verify_zero_adapter(self,rows):
        b,t = self.backend,self.backend.torch
        checks = []
        b.model.eval()
        for row in rows:
            ids = b.encode(row['prompt'],'R0')
            with t.no_grad():
                with_adapter = b._answer_logits([ids])[0].float()
                with b.model.disable_adapter():
                    pure_base = b._answer_logits([ids])[0].float()
            delta = float((with_adapter-pure_base).abs().max())
            checks.append({'id':row['id'],'max_abs_logit_difference':delta,'tolerance':1e-5,
                'passed':math.isfinite(delta) and delta<=1e-5 and int(with_adapter.argmax())==int(pure_base.argmax())})
        return checks


def pretraining_reference(package,wrapper,output,deadline):
    from .engine import evaluate,write
    expected = {'mode':'first_token','registered_queries':len(package['evaluation_requests']),
                'checkpoint':'registered initialization; zero LoRA verified against disabled adapter'}
    if package.get('pre_training_reference') != expected:
        raise ValueError('pretraining reference is not registered in immutable material')
    folder = Path(output)/'pre_training_reference';folder.mkdir(exist_ok=False)
    before = wrapper.backend.fingerprint()
    status = {'status':'running','fixture':False,'checkpoint':'pretraining_zero_LoRA',
        'registered_queries':len(package['evaluation_requests']),'model_updates':0,
        'source_binding':package['_source_binding'],'run_id':package['run']['run_id'],
        'adapter_fingerprint':before,'repeated_across_runs_not_independent':True}
    write(folder/'pretrain_status.json',status)
    def check_time():
        if time.monotonic()+180>=deadline:raise TimeoutError('pretraining reference allocation margin')
    try:
        metrics = evaluate(package,wrapper,folder,check_time)
        if wrapper.backend.fingerprint()!=before or not wrapper.base_unchanged():
            raise ValueError('pretraining scoring changed model parameters')
        metrics.update(checkpoint='pretraining_zero_LoRA',model_updates=0)
        write(folder/'metrics.json',metrics)
        status['status']='complete'
    except BaseException as exc:
        status.update(status='failed_or_incomplete',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write(folder/'pretrain_status.json',status)
