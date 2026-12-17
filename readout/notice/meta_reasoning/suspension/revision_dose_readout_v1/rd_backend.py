"""Backend additions for the dose x readout diagnostic: an audited one-token score and batched, longer
thinking generation.  The v3 backend file is imported unchanged (bound by hash); model loading, LoRA
initialisation, training, saving and loading are its code, untouched.

Two things differ from v3 and are registered as such in the protocol:
  * generation runs several prompts in one left-padded batch (v3 forced one prompt per call) and
  * the cap on new tokens is 3072 instead of 1024.
Greedy decoding in a padded batch is not guaranteed to be bitwise equal to decoding the same prompt alone.
"""
from __future__ import annotations

from .rd_common import MAX_NEW_TOKENS, v3

_backend = v3('backend')
Backend = _backend.Backend
parse_thinking_answer = _backend.parse_thinking_answer


class RDBackend(Backend):
    """v3 Backend plus `score_audit`, `generate_many` and `hardware`."""

    def score_audit(self, ids, top_k=5):
        """Same forward pass and formulas as v3 `score_batch` for one sequence, plus the top-k next tokens."""
        self._validate_batch([ids])
        torch = self.torch
        self.model.eval()
        with torch.no_grad():
            logits = self._answer_logits([ids])
            candidates = logits[:, [self.false_id, self.true_id]]
            logz = torch.logsumexp(logits, dim=-1)
            mass = torch.exp(torch.logsumexp(candidates, dim=-1) - logz)
            top = logits.argmax(dim=-1)
            best = torch.topk(logits[0], top_k)
            row = candidates[0]
        return dict(prediction=int(float(row[1] - row[0]) >= 0), d=float(row[1] - row[0]), mass=float(mass[0]),
                    top_token_id=int(top[0]), logits_false=float(row[0]), logits_true=float(row[1]),
                    top_tokens=[dict(id=int(i), text=self.tokenizer.decode([int(i)]), logprob=float(v - logz[0]))
                                for v, i in zip(best.values, best.indices)])

    def generate_many(self, batch, max_new_tokens=MAX_NEW_TOKENS):
        """Greedy thinking generation for a left-padded batch.  Mirrors v3 `generate_batch` after its split."""
        if not batch:
            return []
        if type(max_new_tokens) is not int or not 0 < max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError('generation limit must be in 1..%d' % MAX_NEW_TOKENS)
        self._validate_batch(batch, generated=max_new_tokens)
        if not self.generation_keeps_last_logit:
            raise RuntimeError('logits_to_keep=1 is required for safe generation')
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
        steps = int(sequences.shape[1] - ids.shape[1])
        records = []
        for i, sequence in enumerate(sequences):
            tokens = sequence[ids.shape[1]:].tolist()
            stop = next((j for j, token in enumerate(tokens) if token in self.eos), None)
            if stop is not None:
                tokens, finish = tokens[:stop + 1], 'stop'
            elif len(tokens) >= max_new_tokens:
                tokens, finish = tokens[:max_new_tokens], 'length'
            else:
                finish = 'missing_stop'
            text = self.tokenizer.decode(tokens, skip_special_tokens=False)
            prediction, status = parse_thinking_answer(text, finish)
            records.append(dict(prediction=prediction, text=text, input_tokens=len(batch[i]),
                                output_tokens=len(tokens), status=status, finish_reason=finish,
                                batch_steps=steps, batch_size=len(batch)))
        return records

    def _last_logprobs(self, batch, left):
        """Next-token log-probabilities at the last real position of each row of one padded forward pass."""
        ids, mask = self._padded(batch, left=left)
        torch = self.torch
        self.model.eval()
        with torch.no_grad(), self._context():
            hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False,
                                   return_dict=True).last_hidden_state
            last = torch.stack([hidden[i, -1] if left else hidden[i, len(seq) - 1] for i, seq in enumerate(batch)])
            logits = self.head(last)
        return torch.log_softmax(logits.float(), dim=-1)

    def padding_probe(self, batch, top_k=20):
        """Each prompt alone versus the same prompt inside a left-padded and inside a right-padded batch.

        The model has stateful linear-attention layers; if padding placed BEFORE a prompt leaked into their
        state, the left-padded numbers would differ from the unpadded ones by more than the right-padded ones do
        (padding placed after a prompt cannot reach it in a causal model, so that difference is numerical only).
        """
        self._validate_batch(batch)
        torch = self.torch
        left, right = self._last_logprobs(batch, True), self._last_logprobs(batch, False)
        width, rows = max(map(len, batch)), []
        for i, seq in enumerate(batch):
            alone = self._last_logprobs([seq], False)[0]
            top = torch.topk(alone, top_k).indices
            rows.append(dict(tokens=len(seq), pad=width - len(seq),
                             left_max_abs=float((left[i, top] - alone[top]).abs().max()),
                             right_max_abs=float((right[i, top] - alone[top]).abs().max()),
                             left_same_top=bool(int(left[i].argmax()) == int(alone.argmax())),
                             right_same_top=bool(int(right[i].argmax()) == int(alone.argmax())),
                             top_token=self.tokenizer.decode([int(alone.argmax())]), top_logprob=float(alone.max())))
        return rows

    def is_out_of_memory(self, exc):
        oom = getattr(self.torch.cuda, 'OutOfMemoryError', None)
        return (oom is not None and isinstance(exc, oom)) or 'out of memory' in repr(exc).lower()

    def release_memory(self):
        import gc
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def hardware(self):
        import socket
        torch = self.torch
        return dict(hostname=socket.gethostname(), torch=torch.__version__,
                    cuda_device=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
