"""Bounded R0 scoring / R2 generation and fresh LoRA training.

This wrapper leaves the shared loader's nonthinking contract unchanged. R2 is
an explicit rendering option here, not an altered model-loading configuration.
CPU tests check mechanics only; the runner must profile the real pinned model.
"""
from __future__ import annotations

from contextlib import nullcontext
import gc
import hashlib
import inspect
import math
import os
from pathlib import Path
import re


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_thinking_answer(text, finish_reason):
    """Never treat a word inside the thinking segment as the final answer."""
    if finish_reason == 'length':
        return None, 'truncated'
    if finish_reason != 'stop' or '</think>' not in text:
        return None, 'invalid_answer'
    answer = text.split('</think>', 1)[1].lstrip()
    # A second thinking block is malformed rather than a source of an answer.
    if '<think>' in answer:
        return None, 'invalid_answer'
    match = re.match(r'(false|true)(?![A-Za-z0-9_])', answer, re.I)
    if match is None:
        return None, 'invalid_answer'
    return int(match.group(1).lower() == 'true'), 'ok'


class TokenizerOnly:
    """Offline encoding and answer IDs. Construct with an already loaded tokenizer."""
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        cfg = config.get('model', config)
        self.kw = dict(cfg.get('chat_template_kwargs', {}))
        if self.kw != {'enable_thinking': False, 'preserve_thinking': False}:
            raise ValueError('loader template must explicitly disable thinking and preservation')
        self.pad = int(cfg['pad_token_id'])
        self.eos = list(cfg.get('eos_token_ids', [tokenizer.eos_token_id]))
        if not self.eos or any(type(t) is not int or t < 0 for t in self.eos):
            raise ValueError('explicit EOS token IDs are required')
        self.bos = cfg.get('bos_token_id', getattr(tokenizer, 'bos_token_id', None))
        limits = config.get('menu', {})
        self.max_input_tokens = int(limits.get('max_input_tokens', 15872))
        self.max_sequence_tokens = int(limits.get('max_sequence_tokens', 16384))
        if not 0 < self.max_input_tokens <= self.max_sequence_tokens:
            raise ValueError('invalid input/sequence limits')

    @classmethod
    def from_config(cls, config):
        from meta_reasoning.suspension.posttraining_pilot.modeling import canonical_hash, validate_model_config
        from transformers import AutoTokenizer
        cfg = validate_model_config(config)
        if cfg.get('local_files_only') is not True:
            raise ValueError('network downloads are not permitted')
        tokenizer = AutoTokenizer.from_pretrained(
            cfg['model_id'], revision=cfg['tokenizer_revision'], use_fast=True,
            local_files_only=True, trust_remote_code=False)
        if not tokenizer.is_fast or canonical_hash(tokenizer.chat_template) != cfg['chat_template_hash']:
            raise ValueError('tokenizer/template differs from the pinned identity')
        return cls(tokenizer, config)

    def _render(self, prompt, mode='R0'):
        if mode not in {'R0', 'R2'} or not isinstance(prompt, str) or not prompt:
            raise ValueError('a nonempty prompt and R0/R2 mode are required')
        switches = dict(enable_thinking=mode == 'R2', preserve_thinking=False)
        return self.tokenizer.apply_chat_template(
            [dict(role='user', content=prompt)], tokenize=False,
            add_generation_prompt=True, **switches)

    def encode(self, prompt, mode='R0'):
        ids = list(self.tokenizer(self._render(prompt, mode), add_special_tokens=False)['input_ids'])
        self._validate_batch([ids])
        return ids

    def word_id(self, word):
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'{word!r} is not one token')
        ref = self._render('Reply with exactly one word.\nAnswer:', 'R0')
        prefix = self.tokenizer.encode(ref, add_special_tokens=False)
        if self.tokenizer.encode(ref + word, add_special_tokens=False) != prefix + ids:
            raise ValueError(f'{word!r} is not one token at the answer boundary')
        return int(ids[0])

    def _validate_batch(self, batch, generated=0):
        if not isinstance(batch, (list, tuple)) or not batch:
            raise ValueError('a nonempty batch is required')
        for ids in batch:
            if not isinstance(ids, (list, tuple)) or not ids:
                raise ValueError('empty token sequence')
            if any(type(t) is not int or t < 0 for t in ids):
                raise ValueError('invalid token ID')
            if len(ids) > self.max_input_tokens or len(ids) + generated > self.max_sequence_tokens:
                raise ValueError('sequence exceeds registered limits; no truncation is allowed')


class Backend(TokenizerOnly):
    def __init__(self, model, tokenizer, text_parts, config, autocast=None):
        import torch
        super().__init__(tokenizer, config)
        self.torch = torch
        self.model = model
        self.backbone, self.head = text_parts
        self.autocast = autocast
        optimizer = config.get('optimizer', {})
        self.max_grad_norm = float(optimizer.get('max_grad_norm', 1.0))
        self.weight_decay = float(optimizer.get('weight_decay', 0.0))
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError('positive finite gradient norm cap required')
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('invalid weight decay')
        self.lora = sorted([(n, p) for n, p in model.named_parameters() if 'lora_' in n])
        if not self.lora:
            raise ValueError('model has no LoRA parameters')
        for name, parameter in model.named_parameters():
            parameter.requires_grad_('lora_' in name)
        if any('lora_A' not in name and 'lora_B' not in name for name, _ in self.lora):
            raise ValueError('unsupported adapter parameter')
        if any(isinstance(m, torch.nn.Dropout) and m.p != 0 for m in model.modules()):
            raise ValueError('nonzero dropout would break the matched deterministic training contract')
        self.frozen_versions = {n: p._version for n, p in model.named_parameters() if 'lora_' not in n}
        self.false_id, self.true_id = self.word_id('false'), self.word_id('true')
        if self.false_id == self.true_id:
            raise ValueError('false and true need distinct token IDs')
        base = model.get_base_model() if hasattr(model, 'get_base_model') else model
        self.generation_keeps_last_logit = 'logits_to_keep' in inspect.signature(base.forward).parameters
        self.optimizer = None
        self.reset_adapter(0)

    @classmethod
    def from_config(cls, config):
        from meta_reasoning.suspension.posttraining_pilot.modeling import _build_model, _text_parts
        import torch
        cfg = config.get('model', {})
        required = {'architecture_family': 'qwen3_5_text', 'compute_dtype': 'bfloat16',
                    'load_in_4bit': False, 'lora_rank': 16, 'lora_alpha': 32,
                    'lora_dropout': 0.0, 'local_files_only': True, 'trust_remote_code': False}
        if any(cfg.get(key) != value for key, value in required.items()):
            raise ValueError('backend configuration differs from the fixed dense BF16 LoRA recipe')
        if cfg.get('chat_template_kwargs') != {'enable_thinking': False, 'preserve_thinking': False}:
            raise ValueError('R2 rendering must not change the shared loader contract')
        model, tokenizer = _build_model(config, trainable=True, create_adapter=True)
        parts = _text_parts(model)
        if parts is None:
            raise RuntimeError('pinned text backbone/head unavailable')
        device = next(model.parameters()).device
        autocast = (lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16)) if device.type == 'cuda' else None
        backend = cls(model, tokenizer, parts, config, autocast)
        if not backend.generation_keeps_last_logit:
            raise RuntimeError('model.forward lacks logits_to_keep; full-vocabulary prefill is forbidden')
        return backend

    def _context(self):
        return self.autocast() if self.autocast else nullcontext()

    def close(self):
        """Release optimizer state. The loaded model stays available for evaluation/reset."""
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer.state.clear()
        self.optimizer = None
        gc.collect()

    def _new_optimizer(self):
        self.close()
        self.optimizer = self.torch.optim.AdamW(
            [p for _, p in self.lora], lr=0.0, weight_decay=self.weight_decay)

    def reset_adapter(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError('nonnegative integer seed required')
        torch = self.torch
        generator = torch.Generator(device='cpu').manual_seed(seed)
        with torch.no_grad():
            for name, p in self.lora:
                if 'lora_A' in name:
                    if p.ndim != 2:
                        raise ValueError('LoRA A must be a matrix')
                    bound = 1 / math.sqrt(p.shape[1])
                    value = (torch.rand(p.shape, generator=generator) * 2 - 1) * bound
                    p.copy_(value.to(device=p.device, dtype=p.dtype))
                else:
                    p.zero_()
        self._new_optimizer()
        self.model.eval()

    def _padded(self, batch, *, left=False):
        self._validate_batch(batch)
        torch = self.torch
        device = next(self.model.parameters()).device
        width = max(map(len, batch))
        ids = torch.full((len(batch), width), self.pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(batch):
            start = width-len(seq) if left else 0
            ids[i, start:start+len(seq)] = torch.tensor(seq, device=device)
            mask[i, start:start+len(seq)] = 1
        return ids, mask

    def _answer_logits(self, batch):
        ids, mask = self._padded(batch)
        with self._context():
            hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False,
                                   return_dict=True).last_hidden_state
            last = self.torch.stack([hidden[i, len(seq)-1] for i, seq in enumerate(batch)])
            logits = self.head(last)
        logits = logits.float()
        if logits.ndim != 2 or logits.shape[0] != len(batch) or not self.torch.isfinite(logits).all():
            raise FloatingPointError('invalid or nonfinite answer logits')
        return logits

    def train_batch(self, examples, lr):
        if not examples or not math.isfinite(float(lr)) or lr <= 0 or self.optimizer is None:
            raise ValueError('examples, active optimizer and positive finite learning rate required')
        if any(type(target) is not int or target not in (self.false_id, self.true_id) for _, target in examples):
            raise ValueError('training targets must be the fixed false/true token IDs')
        torch = self.torch
        self.model.train()
        try:
            for group in self.optimizer.param_groups:
                group['lr'] = float(lr)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self._answer_logits([ids for ids, _ in examples])
            target = torch.tensor([target for _, target in examples], device=logits.device)
            loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            loss.backward()
            params = [p for _, p in self.lora]
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise FloatingPointError('missing or nonfinite gradient; optimizer not stepped')
            norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            return dict(loss=float(loss.detach()), grad_norm=float(norm), learning_rate=float(lr), examples=len(examples))
        finally:
            self.model.eval()

    def score_batch(self, batch):
        if not batch:
            return []
        self._validate_batch(batch)
        if len(batch)>1:
            return [self.score_batch([ids])[0] for ids in batch]
        torch = self.torch
        self.model.eval()
        with torch.no_grad():
            logits = self._answer_logits(batch)
            candidates = logits[:, [self.false_id, self.true_id]]
            logz = torch.logsumexp(logits, dim=-1)
            mass = torch.exp(torch.logsumexp(candidates, dim=-1)-logz)
            top = logits.argmax(dim=-1)
        return [dict(prediction=int(float(row[1]-row[0]) >= 0),
                     d=float(row[1]-row[0]), mass=float(mass[i]), top_token_id=int(top[i]),
                     logits_false=float(row[0]), logits_true=float(row[1]))
                for i, row in enumerate(candidates)]

    def generate_batch(self, batch, seeds=None, max_new_tokens=1024):
        if not batch:
            return []
        if type(max_new_tokens) is not int or not 0 < max_new_tokens <= 1024:
            raise ValueError('generation limit must be in 1..1024')
        self._validate_batch(batch, generated=max_new_tokens)
        if not self.generation_keeps_last_logit:
            raise RuntimeError('logits_to_keep=1 is required for safe generation')
        if seeds is None or type(seeds) is int:
            seeds = [seeds] * len(batch)
        if len(seeds) != len(batch) or any(seed is not None and (type(seed) is not int or seed < 0) for seed in seeds):
            raise ValueError('generation metadata seeds must match the batch')
        if len(batch)>1:
            return [self.generate_batch([ids],seeds=[seed],max_new_tokens=max_new_tokens)[0]
                    for ids,seed in zip(batch,seeds)]
        ids, mask = self._padded(batch, left=True)
        self.model.eval()
        with self.torch.no_grad(), self._context():
            result = self.model.generate(
                input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
                max_new_tokens=max_new_tokens, use_cache=True, logits_to_keep=1,
                return_dict_in_generate=True, output_scores=False,
                eos_token_id=self.eos, pad_token_id=self.pad, bos_token_id=self.bos,
                repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=0)
        sequences = result.sequences
        if sequences.shape[0] != len(batch) or sequences.shape[1] <= ids.shape[1]:
            raise RuntimeError('generation returned incompatible or empty sequences')
        if not self.torch.equal(sequences[:, :ids.shape[1]], ids):
            raise RuntimeError('generation changed its prompt prefix')
        records = []
        for i, sequence in enumerate(sequences):
            tokens = sequence[ids.shape[1]:].tolist()
            stop = next((j for j, token in enumerate(tokens) if token in self.eos), None)
            if stop is not None:
                tokens, finish = tokens[:stop+1], 'stop'
            elif len(tokens) >= max_new_tokens:
                tokens, finish = tokens[:max_new_tokens], 'length'
            else:
                finish = 'missing_stop'
            text = self.tokenizer.decode(tokens, skip_special_tokens=False)
            prediction, status = parse_thinking_answer(text, finish)
            records.append(dict(prediction=prediction, text=text, token_ids=tokens,
                                input_tokens=len(batch[i]), output_tokens=len(tokens),
                                status=status, finish_reason=finish, seed=seeds[i],
                                decoding='greedy; seed metadata does not alter decoding'))
        return records

    def fingerprint(self):
        digest = hashlib.sha256()
        for name, parameter in self.lora:
            digest.update(name.encode('utf-8'))
            digest.update(str(tuple(parameter.shape)).encode('ascii'))
            digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    adapter_fingerprint = fingerprint

    def frozen_unchanged(self):
        """Version-counter guard, not a cryptographic hash of all frozen weights."""
        return self.frozen_versions == {n: p._version for n, p in self.model.named_parameters() if 'lora_' not in n}

    def save_adapter(self, path):
        path = Path(path)
        if path.suffix != '.pt':
            path = Path(str(path)+'.pt')
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation preserves older snapshots. A failed partial write
        # remains evidence; only successful completion receives a receipt.
        with path.open('xb') as handle:
            self.torch.save({name: p.detach().cpu() for name, p in self.lora}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        return dict(path=str(path), file=path.name, bytes=path.stat().st_size,
                    sha256=file_sha256(path), fingerprint=self.fingerprint())

    def load_adapter(self, path, fingerprint=None, sha256=None):
        path = Path(path)
        if sha256 is not None and file_sha256(path) != sha256:
            raise ValueError('saved adapter file hash mismatch')
        state = self.torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(state, dict) or sorted(state) != [name for name, _ in self.lora]:
            raise ValueError('saved adapter parameter keys differ')
        for name, parameter in self.lora:
            value = state[name]
            if not isinstance(value, self.torch.Tensor) or value.shape != parameter.shape or not self.torch.isfinite(value).all():
                raise ValueError('saved adapter tensor invalid: '+name)
        if fingerprint is not None:
            digest = hashlib.sha256()
            for name, _ in self.lora:
                value = state[name]
                digest.update(name.encode('utf-8'))
                digest.update(str(tuple(value.shape)).encode('ascii'))
                digest.update(value.float().contiguous().numpy().tobytes())
            if digest.hexdigest() != fingerprint:
                raise ValueError('saved adapter fingerprint mismatch')
        with self.torch.no_grad():
            for name, parameter in self.lora:
                parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))
        self._new_optimizer()
        self.model.eval()
        if fingerprint is not None and self.fingerprint() != fingerprint:
            raise ValueError('adapter dtype conversion changed the expected fingerprint')
