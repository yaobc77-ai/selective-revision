"""Text-model loading and numerical checks from the archived BF16 backend."""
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
        raise ValueError("Only the unadapted base is used in this study.")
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


