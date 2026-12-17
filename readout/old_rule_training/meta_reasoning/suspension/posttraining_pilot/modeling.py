"""Lazy, pinned dense BF16 LoRA / legacy NF4 backend for SFT, evaluation and PG.

There are no model downloads or heavyweight imports at module import time.
The caller must obtain a runtime execution permit before calling a factory.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import uuid
from typing import Any


class ModelError(RuntimeError):
    pass


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ModelError("model configuration must be an object")
    model = dict(config.get("model", config))
    if (not isinstance(model.get("model_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", model["model_id"])
            or Path(model["model_id"]).exists()):
        raise ModelError("model_id must be a pinned Hub repository ID, not a mutable local directory")
    for key in ("revision", "tokenizer_revision"):
        if not isinstance(model.get(key), str) or not re.fullmatch(r"[0-9a-fA-F]{40}", model[key]):
            raise ModelError(f"{key} must be an immutable 40-hex commit, never a branch/tag")
    if model.get("trust_remote_code", False):
        raise ModelError("remote model code is not permitted")
    if type(model.get("load_in_4bit", True)) is not bool:
        raise ModelError("load_in_4bit must be an explicit boolean")
    if model.get("compute_dtype", "bfloat16") not in {"bfloat16", "float16"}:
        raise ModelError("compute_dtype must be bfloat16 or float16")
    if type(model.get("local_files_only", True)) is not bool:
        raise ModelError("local_files_only must be a boolean")
    for key, default in (("lora_rank", 16), ("lora_alpha", 32)):
        if type(model.get(key, default)) is not int or model.get(key, default) <= 0:
            raise ModelError(f"invalid {key}")
    dropout = model.get("lora_dropout", .05)
    if type(dropout) not in {int, float} or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ModelError("invalid LoRA dropout")
    family = model.get("architecture_family", "auto_causal_lm")
    if family not in {"auto_causal_lm", "qwen3_5_text"}:
        raise ModelError("unsupported architecture_family")
    if model.get("load_in_4bit", True) is False and (family != "qwen3_5_text"
            or model.get("compute_dtype", "bfloat16") != "bfloat16"):
        raise ModelError("unquantized execution is registered only for Qwen text BF16")
    options = model.get("chat_template_kwargs", {})
    if (not isinstance(options, dict) or set(options) - {"enable_thinking", "preserve_thinking"}
            or any(type(value) is not bool for value in options.values())):
        raise ModelError("invalid frozen chat template switches")
    if family == "qwen3_5_text" and options != {"enable_thinking": False, "preserve_thinking": False}:
        raise ModelError("Qwen3.5 text execution requires explicit nonthinking template switches")
    if type(model.get("token_chunk_size", 32)) is not int or model.get("token_chunk_size", 32) <= 0:
        raise ModelError("invalid token_chunk_size")
    if "attn_implementation" in model and model["attn_implementation"] not in {"eager", "sdpa", "flash_attention_2"}:
        raise ModelError("unsupported explicit attention implementation")
    for key in ("expected_text_layers", "expected_text_parameters"):
        if key in model and (type(model[key]) is not int or model[key] <= 0):
            raise ModelError("invalid frozen " + key)
    return model


class SelectedTokenLogprobCollector:
    """Identity logits processor: retain one vocab row, not all generation rows.

    At the next call the preceding selected token is present in input_ids. The
    final token (including EOS) is consumed by finish(). Batch/beam expansion or
    prefix rewriting fails closed. No score is modified or returned by copy.
    """
    is_neutral = True
    retained_score_steps = 1

    def __init__(self, prompt_ids: list[int]):
        self.prefix = list(prompt_ids)
        self.logprobs: list[float] = []
        self.pending = None
        self.calls = 0
        self.finished = False

    def _consume(self, prefix: list[int]) -> None:
        if self.pending is None or len(prefix) != len(self.prefix) + 1 or prefix[:-1] != self.prefix:
            raise ModelError("generation changed the scored prefix or action count")
        token = prefix[-1]
        if not 0 <= token < self.pending.numel():
            raise ModelError("sampled token outside vocabulary")
        value = float(self.pending[token].cpu())
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite sampled-policy log probability")
        self.logprobs.append(value)
        self.prefix, self.pending = list(prefix), None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.finished or input_ids.ndim != 2 or input_ids.shape[0] != 1 or scores.ndim != 2 or scores.shape[0] != 1:
            raise ModelError("selected-token collection requires one unexpanded sequence")
        prefix = input_ids[0].tolist()
        if self.pending is None:
            if self.calls or prefix != self.prefix:
                raise ModelError("generation initial prefix differs from encoded prompt")
        else:
            self._consume(prefix)
        # Independent storage protects the receipt from later in-place model or
        # sampler buffers. FP32 matches the prior output_scores log_softmax.
        self.pending = scores[0].detach().float().log_softmax(-1)
        self.calls += 1
        return scores

    def finish(self, sequence: list[int]) -> list[float]:
        if self.finished:
            raise ModelError("generation score collector was already finalized")
        self._consume(sequence)
        self.finished = True
        if len(self.logprobs) != self.calls:
            raise ModelError("generation did not score every actual token")
        return list(self.logprobs)


def _text_parts(model: Any) -> tuple[Any, Any] | None:
    """Unwrap PEFT without bypassing the LoRA modules inside the backbone."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    return (backbone, head) if callable(backbone) and callable(head) else None


def validate_loading_info(info: dict[str, Any]) -> None:
    """Never accept newly initialized text weights after multimodal extraction."""
    if not isinstance(info, dict) or not {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}.issubset(info):
        raise ModelError("loader did not supply a complete weight integrity report")
    if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")):
        raise ModelError("checkpoint has missing, mismatched or failed converted weights")
    if any(not re.match(r"^(?:model\.visual\.|mtp\.|model\.mtp\.)", name)
           for name in info["unexpected_keys"]):
        raise ModelError("unexpected nonvision checkpoint weights in text-only load")


QWEN_TEXT_LORA_PATTERN = re.compile(
    r"model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))")


def text_lora_targets(model: Any) -> list[str]:
    """Explicit text Linear whitelist; never vision, conv, norm, embedding/head."""
    import torch
    targets = []
    for name, module in model.named_modules():
        if QWEN_TEXT_LORA_PATTERN.fullmatch(name):
            # bitsandbytes Linear4bit is a torch.nn.Linear subclass.
            if not isinstance(module, torch.nn.Linear):
                raise ModelError("a whitelisted text projection is not a Linear module")
            targets.append(name)
    if not targets or not any(".linear_attn." in name for name in targets) or not any(".self_attn." in name for name in targets):
        raise ModelError("text-only LoRA targets lack the expected hybrid attention modules")
    return sorted(targets)


def _set_text_embedding_compute_dtype(model: Any, dtype: Any) -> None:
    """Keep prepared base weights FP32 while starting text activations in BF16.

    bnb Linear4bit returns its *input* dtype, even inside autocast. PEFT upcasts
    the embedding weights to FP32, so autocast alone does not prevent FP32 GDN
    projections/residuals. This differentiable output cast runs after PEFT's
    input-requires-grad hook and applies equally to training, generation, and
    frozen-reference scoring. Norm parameters and gate accumulation stay FP32.
    """
    embedding = model.get_input_embeddings()
    if embedding is None or not hasattr(embedding, "register_forward_hook"):
        raise ModelError("text model has no hookable input embedding")
    if getattr(model, "_cdpg_embedding_dtype_hook", None) is not None:
        raise ModelError("text embedding compute dtype was already configured")
    def cast_output(_module: Any, _inputs: Any, output: Any) -> Any:
        return output.to(dtype=dtype)
    model._cdpg_embedding_dtype_hook = embedding.register_forward_hook(cast_output)
    model._cdpg_embedding_activation_dtype = str(dtype)


def dense_bf16_audit(model: Any, *, expect_trainable: bool) -> dict[str, Any]:
    """Materialized complete text layers, frozen dense base, and LoRA-only grads."""
    import torch
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    layers = getattr(backbone, "layers", None)
    expected = getattr(base.config, "num_hidden_layers", None)
    if type(expected) is not int or expected <= 0 or layers is None or len(layers) != expected:
        raise ModelError("dense BF16 text layers are incomplete")
    quantized = [name for name, module in model.named_modules()
                 if ("bitsandbytes" in type(module).__module__
                     or type(module).__name__ in {"Linear4bit", "Linear8bitLt"})]
    if quantized or getattr(base, "is_loaded_in_4bit", False) or getattr(base, "is_loaded_in_8bit", False):
        raise ModelError("dense BF16 variant contains quantization modules")
    embedding, head = base.get_input_embeddings(), base.get_output_embeddings()
    shape = (getattr(base.config, "vocab_size", None), getattr(base.config, "hidden_size", None))
    if (any(type(value) is not int or value <= 0 for value in shape)
            or tuple(embedding.weight.shape) != shape or tuple(head.weight.shape) != shape):
        raise ModelError("dense BF16 embedding/head shapes differ from the pinned text configuration")
    tied = embedding.weight.data_ptr() == head.weight.data_ptr()
    if tied and not getattr(base.config, "tie_word_embeddings", False):
        raise ModelError("untied dense BF16 embedding and head unexpectedly share storage")
    # Identify the actual, architecture-defined stability Parameters, not a
    # suffix such as '*.norm.weight' that could bless an arbitrary FP32 matrix.
    stability = {}
    def allow(path: str, size: Any) -> None:
        if type(size) is not int or size <= 0:
            return
        parent, _, field = path.rpartition(".")
        try:
            parameter = getattr(base.get_submodule(parent), field)
        except AttributeError:
            return
        if isinstance(parameter, torch.nn.Parameter):
            stability[id(parameter)] = {"architecture_path": path, "shape": (size,)}
    hidden_size = base.config.hidden_size
    allow("model.norm.weight", hidden_size)
    layer_types = getattr(base.config, "layer_types", [])
    for index in range(expected):
        stem = f"model.layers.{index}"
        allow(stem + ".input_layernorm.weight", hidden_size)
        allow(stem + ".post_attention_layernorm.weight", hidden_size)
        block_type = layer_types[index] if len(layer_types) == expected else None
        if block_type == "full_attention":
            for kind in ("q_norm", "k_norm"):
                allow(stem + ".self_attn." + kind + ".weight", getattr(base.config, "head_dim", None))
        elif block_type == "linear_attention":
            allow(stem + ".linear_attn.norm.weight", getattr(base.config, "linear_value_head_dim", None))
            for field in ("A_log", "dt_bias"):
                allow(stem + ".linear_attn." + field, getattr(base.config, "linear_num_value_heads", None))
    counts, adapter_counts, fp32_exceptions = {}, {}, []
    trainable, tensors = 0, 0
    for name, parameter in model.named_parameters():
        tensors += 1
        if parameter.is_meta or parameter.numel() == 0 or type(parameter).__name__ in {"Params4bit", "Int8Params"}:
            raise ModelError("unmaterialized, empty, or quantized parameter in dense BF16 variant")
        is_adapter = "lora_" in name
        target = adapter_counts if is_adapter else counts
        target[str(parameter.dtype)] = target.get(str(parameter.dtype), 0) + parameter.numel()
        if parameter.requires_grad:
            if not is_adapter:
                raise ModelError("dense BF16 base parameter is trainable")
            trainable += parameter.numel()
        if is_adapter:
            if parameter.dtype not in {torch.float32, torch.bfloat16}:
                raise ModelError("unexpected LoRA precision in BF16 variant")
        elif parameter.dtype != torch.bfloat16:
            # Explicitly enumerate small stability parameters; a whole FP32
            # embedding, projection, or head is never silently accepted.
            exception = stability.get(id(parameter))
            if parameter.dtype != torch.float32 or exception is None or tuple(parameter.shape) != exception["shape"]:
                raise ModelError("dense base is not BF16 outside the stated norm/gate exceptions")
            fp32_exceptions.append({"name": name, "parameters": parameter.numel(),
                                   "architecture_path": exception["architecture_path"],
                                   "shape": list(exception["shape"])})
    if not tensors or (expect_trainable and trainable == 0) or (not expect_trainable and trainable):
        raise ModelError("dense BF16 adapter trainability does not match the requested backend")
    buffer_counts = {}
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise ModelError("unmaterialized buffer in dense BF16 variant")
        buffer_counts[str(buffer.dtype)] = buffer_counts.get(str(buffer.dtype), 0) + buffer.numel()
    return {"base_precision": "bfloat16", "quantization_modules": 0,
            "text_layers": len(layers), "expected_text_layers": expected,
            "parameter_tensors": tensors, "all_parameters_materialized": True,
            "all_buffers_materialized": True, "buffer_elements_by_dtype": buffer_counts,
            "embedding_shape": list(embedding.weight.shape), "head_shape": list(head.weight.shape),
            "embedding_head_share_storage": tied,
            "base_parameters_by_dtype": counts, "base_parameters": sum(counts.values()),
            "adapter_parameters_by_dtype": adapter_counts, "trainable_parameters": trainable,
            "fp32_base_exceptions": fp32_exceptions, "only_lora_trainable": True}


def checkpoint_metadata(path: str | Path, *, verify_files: bool = True) -> dict[str, Any]:
    path = Path(path)
    from .schema import read_json
    metadata = read_json(path / "metadata.json")
    if metadata.get("format") != "posttraining-checkpoint-v1":
        raise ModelError("unsupported checkpoint metadata")
    if verify_files:
        for name, digest in metadata.get("files", {}).items():
            candidate = (path / name).resolve()
            if not candidate.is_relative_to(path.resolve()) or not candidate.is_file() or file_hash(candidate) != digest:
                raise ModelError("checkpoint file integrity failure")
        if not {"state.json", "optimizer.pt", "rng.pt"}.issubset(metadata.get("files", {})):
            raise ModelError("checkpoint lacks optimizer/RNG/state receipts")
    return metadata


def _rng_state(torch: Any) -> dict[str, Any]:
    result = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy
        result["numpy"] = numpy.random.get_state()
    except ImportError:
        pass
    return result


def _restore_rng(torch: Any, state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        if not torch.cuda.is_available():
            raise ModelError("CUDA RNG checkpoint cannot be resumed on a CPU backend")
        torch.cuda.set_rng_state_all(state["cuda"])
    if "numpy" in state:
        import numpy
        numpy.random.set_state(state["numpy"])


class HFBackend:
    def __init__(self, model: Any, tokenizer: Any, config: dict[str, Any], *, reference: Any = None,
                 optimizer: Any = None, parent_checkpoint: str | Path | None = None):
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.reference, self.optimizer = reference, optimizer
        self.parent_checkpoint = str(Path(parent_checkpoint).resolve()) if parent_checkpoint else None
        self.step_count = 0
        self.last_logprob_max_error = 0.0
        self.model_config = validate_model_config(config)
        self.chat_template_kwargs = dict(self.model_config.get("chat_template_kwargs", {}))
        self.tokenizer._cdpg_chat_template_kwargs = dict(self.chat_template_kwargs)
        self.token_chunk_size = self.model_config.get("token_chunk_size", 32)
        self.last_score_diagnostics: dict[str, Any] = {}
        settings = config.get("pg", {}) if reference is not None else config.get("sft", {})
        self.max_seq_length = int(settings.get("max_seq_length", 16384))
        self.generation_only = False
        self.logprob_atol = float(config.get("pg", {}).get("logprob_atol", 0.02))
        if not math.isfinite(self.logprob_atol) or self.logprob_atol < 0:
            raise ModelError("invalid old-policy log-probability tolerance")

    @property
    def device(self) -> Any:
        return next(self.model.parameters()).device

    def autocast_context(self) -> Any:
        """PEFT may keep embeddings/norms FP32; CUDA Linear compute is explicit."""
        import torch
        return (torch.autocast(device_type="cuda", dtype=getattr(torch, self.model_config.get("compute_dtype", "bfloat16")))
                if self.device.type == "cuda" else nullcontext())

    def _chunk_logprobs(self, hidden: Any, targets: Any, head: Any, *, grad: bool) -> Any:
        import torch
        import torch.nn.functional as functional
        from torch.utils.checkpoint import checkpoint
        if type(self.token_chunk_size) is not int or self.token_chunk_size <= 0:
            raise ModelError("invalid scoring chunk size")
        if hidden.ndim != 2 or targets.ndim != 1 or len(hidden) != len(targets) or not len(targets):
            raise ModelError("invalid hidden/token scoring shapes")
        chunks, dtypes = [], set()
        checkpoint_head = bool(grad and torch.is_grad_enabled())
        def score(part: Any, tokens: Any) -> Any:
            with self.autocast_context():
                logits = head(part)
            dtypes.add(str(logits.dtype))
            if logits.ndim != 2 or logits.shape[0] != len(tokens):
                raise ModelError("output head returned incompatible token logits")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite token logits")
            return -functional.cross_entropy(logits.float(), tokens, reduction="none")
        # Keep one consistent compute context across forward chunks. Torch 2.8
        # does not cache casts of frozen FP32 head weights, so every chunk may
        # recast that head; calibration must measure this cost. Recomputation
        # also explicitly re-enters autocast.
        with self.autocast_context():
            for start in range(0, len(targets), self.token_chunk_size):
                part, tokens = hidden[start:start + self.token_chunk_size], targets[start:start + self.token_chunk_size]
                chunks.append(checkpoint(score, part, tokens, use_reentrant=False, preserve_rng_state=True)
                              if checkpoint_head else score(part, tokens))
        self.last_score_diagnostics = {"path": "backbone_chunked_head", "chunk_count": len(chunks),
            "chunk_size": self.token_chunk_size, "hidden_dtype": str(hidden.dtype),
            "logits_dtype": sorted(dtypes), "scored_tokens": len(targets), "checkpoint_head": checkpoint_head}
        return torch.cat(chunks)

    def training_losses(self, batch: dict[str, Any]) -> tuple[Any, Any]:
        """Causal target-only loss; no [batch,sequence,vocabulary] allocation.

        Checkpoint each head/CE chunk so backward also retains only hidden inputs
        and scalar token losses. The backbone retains its own configured gradient
        checkpointing. Record/group weights are identical to record_losses.
        """
        import torch
        from .collator import IGNORE_INDEX, MaskError, record_losses, reduce_record_losses
        labels, groups = batch["labels"], batch["group_ids"]
        if (labels.ndim != 2 or labels.shape != groups.shape or labels.shape != batch["input_ids"].shape
                or labels.shape[1] < 2 or len(batch["kinds"]) != labels.shape[0]
                or torch.any(labels[:, 0] != IGNORE_INDEX)
                or torch.any((labels == IGNORE_INDEX) != (groups == 0))):
            raise MaskError("invalid causal label/group layout")
        parts = _text_parts(self.model)
        if parts is None:
            if self.model_config.get("architecture_family") == "qwen3_5_text":
                raise ModelError("Qwen text-only backbone/head not available")
            with self.autocast_context():
                logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
            self.last_score_diagnostics = {"path": "compatibility_full_logits"}
            return record_losses(logits, labels, groups, batch["kinds"], token_chunk_size=self.token_chunk_size)
        backbone, head = parts
        with self.autocast_context():
            hidden = backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                              use_cache=False, return_dict=True).last_hidden_state
        shifted_groups, shifted_labels = groups[:, 1:], labels[:, 1:]
        mask = shifted_labels != IGNORE_INDEX
        scalar_losses = hidden.new_zeros(shifted_labels.shape, dtype=torch.float32)
        if bool(mask.any()):
            logprobs = self._chunk_logprobs(hidden[:, :-1][mask], shifted_labels[mask], head, grad=True)
            scalar_losses = scalar_losses.masked_scatter(mask, -logprobs)
        else:
            self.last_score_diagnostics = {"path": "backbone_chunked_head", "chunk_count": 0,
                "chunk_size": self.token_chunk_size, "hidden_dtype": str(hidden.dtype),
                "logits_dtype": [], "scored_tokens": 0, "checkpoint_head": False}
        return reduce_record_losses(scalar_losses, shifted_groups, batch["kinds"], zero_source=hidden)

    def _scores(self, model: Any, prompt_ids: list[int], token_ids: list[int], *, grad: bool) -> Any:
        import torch
        if not prompt_ids or not token_ids or len(prompt_ids) + len(token_ids) > self.max_seq_length:
            raise ModelError("empty or overlength scored trajectory")
        if any(type(token) is not int or token < 0 for token in prompt_ids + token_ids):
            raise ModelError("invalid trajectory token IDs")
        device = next(model.parameters()).device
        ids = torch.tensor([prompt_ids + token_ids], dtype=torch.long, device=device)
        with nullcontext() if grad else torch.no_grad():
            parts = _text_parts(model)
            targets = torch.tensor(token_ids, device=device)
            if parts is not None:
                backbone, head = parts
                with self.autocast_context():
                    hidden = backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                      return_dict=True).last_hidden_state
                action_hidden = hidden[0, len(prompt_ids) - 1:len(prompt_ids) + len(token_ids) - 1]
                scores = self._chunk_logprobs(action_hidden, targets, head, grad=grad)
            else:
                if self.model_config.get("architecture_family") == "qwen3_5_text":
                    raise ModelError("Qwen text-only backbone/head not available")
                with self.autocast_context():
                    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
                action_logits = logits[0, len(prompt_ids) - 1:len(prompt_ids) + len(token_ids) - 1]
                import torch.nn.functional as functional
                scores = torch.cat([-functional.cross_entropy(action_logits[start:start + self.token_chunk_size].float(),
                                   targets[start:start + self.token_chunk_size], reduction="none")
                                    for start in range(0, len(targets), self.token_chunk_size)])
                self.last_score_diagnostics = {"path": "compatibility_full_logits"}
        if not torch.isfinite(scores).all():
            raise FloatingPointError("nonfinite trajectory log probabilities")
        return scores

    def generate(self, messages: list[dict[str, str]], *, max_new_tokens: int, seed: int) -> dict[str, Any]:
        import torch
        from transformers import (GenerationConfig, LogitsProcessorList, TemperatureLogitsWarper,
                                  TopKLogitsWarper, TopPLogitsWarper)
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ModelError("positive generation cap required")
        from .collator import template_options
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **template_options(self.tokenizer, self.chat_template_kwargs))
        encoded = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        prompt_ids = encoded["input_ids"][0].tolist()
        if len(prompt_ids) + max_new_tokens > self.max_seq_length:
            raise ModelError("input plus generation cap exceeds limit; input truncation is forbidden")
        eos = self.config.get("model", {}).get("eos_token_ids", [self.tokenizer.eos_token_id])
        if not isinstance(eos, list) or not eos or any(type(value) is not int for value in eos):
            raise ModelError("invalid EOS configuration")
        options = self.config.get("generation", {}) if self.generation_only else {}
        temperature = float(options.get("temperature", 1.0))
        top_p, top_k = float(options.get("top_p", 1.0)), int(options.get("top_k", 0))
        do_sample = options.get("do_sample", True)
        if type(do_sample) is not bool or not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ModelError("invalid frozen generation settings")
        # Put explicit frozen warpers BEFORE the identity collector. HF appends
        # built-in sampling warpers after custom processors, so neutralize those
        # defaults rather than accidentally recording pre-temperature scores.
        processors = LogitsProcessorList()
        if do_sample:
            if temperature != 1.0:
                processors.append(TemperatureLogitsWarper(temperature))
            if top_k:
                processors.append(TopKLogitsWarper(top_k))
            if top_p < 1.0:
                processors.append(TopPLogitsWarper(top_p))
        collector = SelectedTokenLogprobCollector(prompt_ids)
        processors.append(collector)
        generation = GenerationConfig(do_sample=do_sample, temperature=1.0, top_p=1.0, top_k=0,
                                      repetition_penalty=1.0, num_beams=1, max_new_tokens=max_new_tokens,
                                      eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id,
                                      bos_token_id=self.tokenizer.bos_token_id,
                                      use_cache=True, return_dict_in_generate=True, output_scores=False)
        self.model.eval()
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad(), self.autocast_context():
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            result = self.model.generate(**{key: value.to(self.device) for key, value in encoded.items()},
                                         generation_config=generation, logits_processor=processors)
        tokens = result.sequences[0, len(prompt_ids):].tolist()
        if not tokens:
            raise ModelError("generation did not return action tokens")
        logprobs = collector.finish(result.sequences[0].tolist())
        if not all(math.isfinite(value) for value in logprobs):
            raise FloatingPointError("nonfinite sampled-policy log probabilities")
        return {"text": self.tokenizer.decode(tokens, skip_special_tokens=True), "prompt_ids": prompt_ids,
                "token_ids": tokens, "token_logprobs": logprobs, "eos_token_ids": eos,
                "finish_reason": "stop" if tokens[-1] in eos else "length",
                "usage": {"input_tokens": len(prompt_ids), "output_tokens": len(tokens)},
                "score_collection": "selected_token_stream_v1", "retained_score_steps": 1}

    def reference_logprobs(self, prompt_ids: list[int], token_ids: list[int]) -> list[float]:
        if self.reference is None:
            raise ModelError("a frozen parent reference is required")
        self.reference.eval()
        return self._scores(self.reference, prompt_ids, token_ids, grad=False).cpu().tolist()

    def zero_grad(self) -> None:
        if self.optimizer is None:
            raise ModelError("optimizer is not configured")
        self.optimizer.zero_grad(set_to_none=True)
        self.last_logprob_max_error = 0.0

    def backward_logprob_sum(self, prompt_ids: list[int], token_ids: list[int], *, coefficient: float,
                             expected_logprobs: list[float]) -> float:
        import torch
        if len(token_ids) != len(expected_logprobs) or not math.isfinite(coefficient):
            raise ModelError("invalid old-policy receipt or loss coefficient")
        self.model.train()
        current = self._scores(self.model, prompt_ids, token_ids, grad=True)
        expected = torch.tensor(expected_logprobs, device=current.device, dtype=current.dtype)
        if not torch.isfinite(expected).all():
            raise FloatingPointError("nonfinite expected log probabilities")
        error = float((current.detach() - expected).abs().max())
        self.last_logprob_max_error = max(self.last_logprob_max_error, error)
        if error > self.logprob_atol:
            raise ModelError("current policy differs from frozen sampled old policy beyond tolerance")
        loss = coefficient * current.sum()
        loss.backward()
        return float(loss.detach())

    def step(self, *, max_grad_norm: float) -> dict[str, Any]:
        import torch
        if self.optimizer is None or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ModelError("invalid optimizer or gradient cap")
        parameters = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not parameters or any(not torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError("missing or nonfinite gradients; optimizer was not stepped")
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.step_count += 1
        return {"grad_norm": float(norm), "step_count": self.step_count,
                "old_logprob_max_error": self.last_logprob_max_error}

    def policy_fingerprint(self) -> str:
        import torch
        digest = hashlib.sha256()
        for name, parameter in sorted(self.model.named_parameters()):
            if "lora_" in name:
                digest.update(name.encode())
                digest.update(str(tuple(parameter.shape)).encode())
                digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def save_checkpoint(self, path: str | Path, *, state: dict[str, Any] | None = None) -> dict[str, Any]:
        import torch
        path = Path(path)
        if path.exists() or self.optimizer is None:
            raise ModelError("checkpoint must be fresh and optimizer must exist")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.parent / (".checkpoint-" + uuid.uuid4().hex)
        temporary.mkdir()
        self.model.save_pretrained(temporary / "adapter", safe_serialization=True)
        self.tokenizer.save_pretrained(temporary / "tokenizer")
        torch.save(self.optimizer.state_dict(), temporary / "optimizer.pt")
        torch.save(_rng_state(torch), temporary / "rng.pt")
        stage = "pg" if self.reference is not None else "sft"
        saved_state = state if state is not None else {"stage": stage, "arm": self.config.get("arm")}
        (temporary / "state.json").write_text(json.dumps(saved_state, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        metadata = {"format": "posttraining-checkpoint-v1", "model": self.model_config,
                    "stage": saved_state.get("stage", stage), "arm": saved_state.get("arm", self.config.get("arm")),
                    "status": saved_state.get("status", "checkpoint"),
                    "engineering_only": saved_state.get("engineering_only"),
                    "accepted_pool_hash": saved_state.get("accepted_pool_hash"),
                    "config_hash": canonical_hash(self.config), "parent_checkpoint": self.parent_checkpoint,
                    "policy_fingerprint": self.policy_fingerprint(), "step_count": self.step_count,
                    "chat_template_hash": canonical_hash(self.tokenizer.chat_template),
                    "versions": {name: importlib.metadata.version(name) for name in
                                 ("torch", "transformers", "peft", "bitsandbytes")},
                    "files": {str(file.relative_to(temporary)).replace("\\", "/"): file_hash(file)
                              for file in temporary.rglob("*") if file.is_file()}}
        (temporary / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        if path.exists():
            raise ModelError("refusing checkpoint replacement")
        temporary.rename(path)
        return metadata

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        import torch
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
        path = Path(path)
        metadata = checkpoint_metadata(path)
        if (metadata["model"] != self.model_config or metadata["config_hash"] != canonical_hash(self.config)
                or metadata["chat_template_hash"] != canonical_hash(self.tokenizer.chat_template)):
            raise ModelError("checkpoint configuration/tokenizer differs from this run")
        weights = load_peft_weights(str(path / "adapter"), device=str(self.device))
        set_peft_model_state_dict(self.model, weights)
        if self.policy_fingerprint() != metadata["policy_fingerprint"]:
            raise ModelError("adapter reload fingerprint mismatch")
        self.optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False))
        _restore_rng(torch, torch.load(path / "rng.pt", map_location="cpu", weights_only=False))
        self.step_count = int(metadata["step_count"])
        from .schema import read_json
        return read_json(path / "state.json")


def _build_model(config: dict[str, Any], *, adapter_path: Path | None = None, trainable: bool = True,
                 pg: bool = False, create_adapter: bool = True) -> tuple[Any, Any]:
    model_config = validate_model_config(config)
    template_hash = model_config.get("chat_template_hash")
    if not isinstance(template_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", template_hash):
        raise ModelError("execute requires a frozen model.chat_template_hash")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise ModelError("the registered model backend requires CUDA; no CPU fallback")
    dtype = getattr(torch, model_config.get("compute_dtype", "bfloat16"))
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ModelError("BF16 unsupported; change and freeze an explicit FP16 configuration")
    common = {"local_files_only": model_config.get("local_files_only", True), "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_config["model_id"], revision=model_config["tokenizer_revision"], use_fast=True, **common)
    if not tokenizer.is_fast or not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ModelError("pinned fast tokenizer, chat template and EOS are required")
    if canonical_hash(tokenizer.chat_template) != template_hash:
        raise ModelError("pinned tokenizer chat template differs from frozen configuration")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer._cdpg_chat_template_kwargs = dict(model_config.get("chat_template_kwargs", {}))
    quantized = model_config.get("load_in_4bit", True)
    device = model_config.get("device", "cuda:0")
    load_options = {"revision": model_config["revision"], "torch_dtype": dtype,
                    "device_map": {"": device}, **common}
    if quantized:
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if "attn_implementation" in model_config:
        load_options["attn_implementation"] = model_config["attn_implementation"]
    if model_config.get("architecture_family") == "qwen3_5_text":
        # TF 5.13's qwen3_5_text conversion mapping removes language_model
        # under model (conversion_mapping.py PrefixChange). Supplying the text
        # config instantiates no visual tower. Never use AutoModel on this
        # multimodal repository, and never silently initialize missing weights.
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        text_config = Qwen3_5TextConfig.from_pretrained(model_config["model_id"],
            revision=model_config["revision"], **common)
        if text_config.model_type != "qwen3_5_text":
            raise ModelError("repository does not expose the required text configuration")
        model, loading_info = Qwen3_5ForCausalLM.from_pretrained(model_config["model_id"],
            config=text_config, output_loading_info=True, **load_options)
        validate_loading_info(loading_info)
        if any("visual" in name.split(".") for name, _ in model.named_modules()):
            raise ModelError("text-only loader unexpectedly instantiated a visual tower")
        model._cdpg_loading_info = {key: sorted(value) if isinstance(value, (set, list, tuple)) else value
                                    for key, value in loading_info.items()}
        targets = text_lora_targets(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_config["model_id"], **load_options)
        targets = "all-linear"
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(trainable and model_config.get("gradient_checkpointing", True)))
    else:
        # Do NOT call the k-bit preparation helper: it upcasts dense BF16 base
        # tensors to FP32. Keep original dense base weights frozen in BF16.
        model.requires_grad_(False)
        if trainable and model_config.get("gradient_checkpointing", True):
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if model_config.get("architecture_family") == "qwen3_5_text":
        _set_text_embedding_compute_dtype(model, dtype)
    if adapter_path is not None:
        metadata = checkpoint_metadata(adapter_path)
        if metadata["model"] != model_config or metadata["chat_template_hash"] != canonical_hash(tokenizer.chat_template):
            raise ModelError("parent checkpoint model/tokenizer mismatch")
        model = PeftModel.from_pretrained(model, str(adapter_path / "adapter"), is_trainable=trainable)
    elif create_adapter:
        model = get_peft_model(model, LoraConfig(r=int(model_config.get("lora_rank", 16)),
            lora_alpha=int(model_config.get("lora_alpha", 32)), lora_dropout=float(model_config.get("lora_dropout", 0.05)),
            target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.config.use_cache = False
    if pg:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    for name, parameter in model.named_parameters():
        if not trainable:
            parameter.requires_grad_(False)
        elif parameter.requires_grad and "lora_" not in name:
            raise ModelError("a non-adapter base parameter is trainable")
        elif parameter.requires_grad and model_config.get("architecture_family") == "qwen3_5_text":
            # Names acquire PEFT prefixes and lora_A/B suffixes; the underlying
            # projection still must be one of the exact enumerated text paths.
            if not any(("." + target + ".lora_") in ("." + name) for target in targets):
                raise ModelError("trainable adapter lies outside the text Linear whitelist")
    if trainable and not any(p.requires_grad for p in model.parameters()):
        raise ModelError("no trainable adapter parameters")
    if not quantized:
        audit = dense_bf16_audit(model, expect_trainable=trainable)
        for field, actual in (("expected_text_layers", audit["text_layers"]),
                              ("expected_text_parameters", audit["base_parameters"])):
            if field in model_config and (type(model_config[field]) is not int or model_config[field] != actual):
                raise ModelError("dense BF16 model differs from the frozen " + field)
        model._cdpg_dense_bf16_audit = audit
    return model, tokenizer


def load_sft_backend(config: dict[str, Any]) -> HFBackend:
    model, tokenizer = _build_model(config)
    return HFBackend(model, tokenizer, config)


def load_pg_backend(config: dict[str, Any], parent_checkpoint: str | Path) -> HFBackend:
    import torch
    path = Path(parent_checkpoint)
    parent = checkpoint_metadata(path)
    from .schema import read_json
    parent_state = read_json(path / "state.json")
    expected_parent = {"C+PG": "C", "D+PG": "D"}.get(config.get("arm"))
    if (expected_parent is None or parent.get("stage") != "sft" or parent.get("arm") != expected_parent
            or parent.get("status") != "complete"):
        raise ModelError("PG requires its own C/D SFT parent, never another arm or a PG checkpoint")
    if parent_state.get("engineering_only") is not False or not parent_state.get("accepted_pool_hash"):
        raise ModelError("formal PG requires a verified formal SFT parent, never an engineering fixture")
    actor, tokenizer = _build_model(config, adapter_path=path, pg=True)
    reference, _ = _build_model(config, adapter_path=path, trainable=False, pg=True)
    reference.eval()
    pg = config.get("pg", {})
    optimizer = torch.optim.AdamW([parameter for parameter in actor.parameters() if parameter.requires_grad],
        lr=float(pg.get("learning_rate", 1e-5)), betas=(float(pg.get("beta1", .9)), float(pg.get("beta2", .999))),
        eps=float(pg.get("eps", 1e-8)), weight_decay=float(pg.get("weight_decay", 0.0)))
    return HFBackend(actor, tokenizer, config, reference=reference, optimizer=optimizer, parent_checkpoint=path)


def load_generation_backend(config: dict[str, Any], adapter_path: str | Path | None = None) -> HFBackend:
    """Inference only: true unadapted base for B/S, or a validated saved adapter."""
    path = Path(adapter_path) if adapter_path is not None else None
    model, tokenizer = _build_model(config, adapter_path=path, trainable=False, create_adapter=False)
    model.eval()
    backend = HFBackend(model, tokenizer, config, parent_checkpoint=path)
    backend.generation_only = True
    backend.max_seq_length = int(config.get("generation", {}).get("max_seq_length", 16384))
    return backend
