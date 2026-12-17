"""Target-only SFT masks. Importing this module requires only the standard library.

Offsets are checked against the *rendered* chat template. We fail closed when a
token overlaps a target/group boundary, or when the template changes target text.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

IGNORE_INDEX = -100
GROUP_IDS = {"masked": 0, "code": 1, "action": 2, "grounds": 3}

# Audited Qwen3.8 snapshot: the closed role/content-only final assistant branch
# emits a fixed empty-think prefix, content|trim, then the fixed im_end suffix.
# A different template is never authorized for raw-target insertion by probes.
QWEN_RAW_TARGET_TEMPLATE_HASH = "924d3fcc64873b375d5909e8a664ba0aca97c9d6381f5ebda004d1b8a2fb4d64"
QWEN_NONTHINKING = {"enable_thinking": False, "preserve_thinking": False}
QWEN_STRUCTURAL_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>",
                        "<tool_response>", "</tool_response>", "<function=", "</function>",
                        "<parameter=", "</parameter>")


class MaskError(ValueError):
    pass


def validate_record(record: dict[str, Any]) -> None:
    required = {"record_id", "pair_id", "history_id", "split", "kind", "messages", "target", "segments", "metadata"}
    if not isinstance(record, dict) or set(record) != required:
        raise MaskError("SFT record fields do not match the closed schema")
    if any(not isinstance(record[k], str) or not record[k] for k in ("record_id", "pair_id", "history_id")):
        raise MaskError("record/pair/history identifiers must be nonempty strings")
    if record["split"] != "train" or record["kind"] not in ("code", "process"):
        raise MaskError("only train code/process records may enter SFT")
    if not isinstance(record["metadata"], dict):
        raise MaskError("metadata must be an object")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise MaskError("messages must be a nonempty list")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in {"system", "user", "assistant", "tool"}
                or not isinstance(message["content"], str)):
            raise MaskError("invalid message; private metadata is never rendered")
    target, segments = record["target"], record["segments"]
    if not isinstance(target, str) or not target or not isinstance(segments, list) or not segments:
        raise MaskError("a target and its complete character segmentation are required")
    cursor, seen = 0, set()
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) != {"start", "end", "group"}:
            raise MaskError("invalid segment schema")
        start, end, group = segment["start"], segment["end"], segment["group"]
        if type(start) is not int or type(end) is not int or start != cursor or not start < end <= len(target):
            raise MaskError("segments must cover every target character once, in order")
        allowed = {"code"} if record["kind"] == "code" else {"action", "grounds"}
        if group not in allowed:
            raise MaskError("segment group does not match the record kind")
        seen.add(group)
        cursor = end
    if cursor != len(target) or (record["kind"] == "process" and seen != {"action", "grounds"}):
        raise MaskError("incomplete target or missing process loss part")


@dataclass
class EncodedRecord:
    record_id: str
    kind: str
    input_ids: list[int]
    labels: list[int]
    group_ids: list[int]
    target_start: int
    target_end: int


def template_options(tokenizer: Any, chat_template_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """One frozen template option set for target masking and generation."""
    options = (getattr(tokenizer, "_cdpg_chat_template_kwargs", {})
               if chat_template_kwargs is None else chat_template_kwargs)
    if not isinstance(options, dict) or set(options) - {"enable_thinking", "preserve_thinking"}:
        raise MaskError("unsupported chat template options")
    if any(type(value) is not bool for value in options.values()):
        raise MaskError("chat template switches must be booleans")
    return dict(options)


def _render_target(record: dict[str, Any], tokenizer: Any, marker: str,
                   options: dict[str, Any]) -> tuple[str, str]:
    """Render a current target losslessly, with a narrow audited Qwen exception.

    Standard templates must preserve native target text exactly. The ONE
    registered Qwen nonthinking template trims outer whitespace; we instead
    splice the unchanged target into its fixed assistant envelope. The known
    hash and closed message schema justify the envelope's content independence;
    two sentinels are runtime guards, not a proof for arbitrary templates.
    """
    target, messages = record["target"], record["messages"]
    def render(text: str) -> str:
        return tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": text}],
            tokenize=False, add_generation_prompt=False, **options)
    probe, native = render(marker), render(target)
    if not isinstance(probe, str) or probe.count(marker) != 1:
        raise MaskError("chat template does not expose a unique final target")
    prefix, suffix = probe.split(marker)
    template = getattr(tokenizer, "chat_template", None)
    digest = (hashlib.sha256(json.dumps(template, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
              if isinstance(template, str) else None)
    if digest == QWEN_RAW_TARGET_TEMPLATE_HASH and options == QWEN_NONTHINKING:
        if not target.strip():
            raise MaskError("Qwen raw target cannot contain only whitespace")
        if any(tag in target for tag in QWEN_STRUCTURAL_TAGS):
            raise MaskError("target contains an embedded Qwen structural control tag")
        second = "PILOT_RAW_TARGET_" + hashlib.sha256((marker + "second").encode()).hexdigest()
        if second in target or any(second in message["content"] for message in messages):
            raise MaskError("second target locator collision")
        second_probe = render(second)
        generation_prefix = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, **options)
        if (not isinstance(second_probe, str) or second_probe.count(second) != 1
                or second_probe != prefix + second + suffix
                or prefix != generation_prefix or suffix != "<|im_end|>\n"):
            raise MaskError("Qwen raw-target envelope differs from the generation prefix or fixed suffix")
        if native != prefix + target.strip() + suffix:
            raise MaskError("Qwen template performs more than its audited outer whitespace trim")
        return prefix + target + suffix, prefix
    if native != prefix + target + suffix:
        raise MaskError("chat template transforms the target; offsets would be ambiguous")
    return native, prefix


def encode_record(record: dict[str, Any], tokenizer: Any, max_seq_length: int, *,
                  chat_template_kwargs: dict[str, Any] | None = None) -> EncodedRecord:
    validate_record(record)
    if not getattr(tokenizer, "is_fast", False):
        raise MaskError("a fast tokenizer with character offsets is required")
    if type(max_seq_length) is not int or max_seq_length < 2:
        raise MaskError("invalid maximum sequence length")
    target = record["target"]
    for special in getattr(tokenizer, "all_special_tokens", []):
        if special and special in target:
            raise MaskError("target contains an embedded tokenizer control token")
    marker = "PILOT_TARGET_" + hashlib.sha256((record["record_id"] + target).encode()).hexdigest()
    if marker in target or any(marker in message["content"] for message in record["messages"]):
        raise MaskError("target locator collision")
    options = template_options(tokenizer, chat_template_kwargs)
    rendered, prefix = _render_target(record, tokenizer, marker, options)
    begin, end = len(prefix), len(prefix) + len(target)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), list(encoded["offset_mapping"])
    if len(ids) != len(offsets):
        raise MaskError("token IDs and offset counts differ")
    labels, groups, covered = [IGNORE_INDEX] * len(ids), [0] * len(ids), set()
    for index, (left, right) in enumerate(offsets):
        if left == right:
            continue
        if not (0 <= left < right <= len(rendered)):
            raise MaskError("invalid tokenizer character offset")
        if right <= begin or left >= end:
            continue
        if left < begin or right > end:
            raise MaskError("token crosses the current-target boundary")
        local_left, local_right = left - begin, right - begin
        owners = [s for s in record["segments"] if s["start"] <= local_left and local_right <= s["end"]]
        if len(owners) != 1:
            raise MaskError("token crosses a loss-group boundary")
        labels[index], groups[index] = ids[index], GROUP_IDS[owners[0]["group"]]
        covered.update(range(local_left, local_right))
    if len(covered) != len(target):
        raise MaskError("token offsets do not cover the exact target")
    eos_id = tokenizer.eos_token_id
    if type(eos_id) is not int:
        raise MaskError("an explicit integer EOS token is required")
    last_target_token = max(i for i, group in enumerate(groups) if group)
    eos_candidates = [i for i, ((left, right), token) in enumerate(zip(offsets, ids))
                      if i > last_target_token and token == eos_id and (left >= end or left == right == 0)]
    last_group = GROUP_IDS[record["segments"][-1]["group"]]
    if eos_candidates:
        labels[eos_candidates[0]], groups[eos_candidates[0]] = eos_id, last_group
    else:
        ids.append(eos_id)
        labels.append(eos_id)
        groups.append(last_group)
    if len(ids) > max_seq_length:
        raise MaskError("sequence exceeds configured limit; truncation is forbidden")
    if labels[0] != IGNORE_INDEX:
        raise MaskError("first token cannot have a causal prediction target")
    required_groups = {1} if record["kind"] == "code" else {2, 3}
    if not required_groups.issubset(set(groups)):
        raise MaskError("a required loss part has no tokens")
    return EncodedRecord(record["record_id"], record["kind"], ids, labels, groups, begin, end)


def pad_records(records: list[EncodedRecord], pad_token_id: int) -> dict[str, Any]:
    if not records:
        raise MaskError("cannot collate an empty microbatch")
    width = max(len(record.input_ids) for record in records)
    result = {key: [] for key in ("input_ids", "attention_mask", "labels", "group_ids")}
    for record in records:
        padding = width - len(record.input_ids)
        result["input_ids"].append(record.input_ids + [pad_token_id] * padding)
        result["attention_mask"].append([1] * len(record.input_ids) + [0] * padding)
        result["labels"].append(record.labels + [IGNORE_INDEX] * padding)
        result["group_ids"].append(record.group_ids + [0] * padding)
    result["kinds"] = [record.kind for record in records]
    result["record_ids"] = [record.record_id for record in records]
    return result


def tensor_batch(records: list[EncodedRecord], pad_token_id: int, device: Any = None) -> dict[str, Any]:
    import torch
    batch = pad_records(records, pad_token_id)
    for key in ("input_ids", "attention_mask", "labels", "group_ids"):
        batch[key] = torch.tensor(batch[key], dtype=torch.long, device=device)
    return batch


def reduce_record_losses(token_losses: Any, shifted_groups: Any, kinds: list[str], *,
                         zero_source: Any) -> tuple[Any, Any]:
    """Reduce already shifted scalar token losses without allocating vocab logits."""
    import torch
    if token_losses.shape != shifted_groups.shape or len(kinds) != shifted_groups.shape[0]:
        raise MaskError("incompatible token loss/group shapes")
    losses, active = [], []
    for index, kind in enumerate(kinds):
        groups = shifted_groups[index]
        count = int((groups != 0).sum())
        if not count:
            losses.append(zero_source[index].sum() * 0.0)
            active.append(False)
        elif kind == "code" and torch.all((groups == 0) | (groups == 1)):
            losses.append(token_losses[index][groups == 1].mean())
            active.append(True)
        elif kind == "process" and torch.all((groups == 0) | (groups == 2) | (groups == 3)):
            if not torch.any(groups == 2) or not torch.any(groups == 3):
                raise MaskError("process action or grounds part is empty")
            losses.append(0.5 * token_losses[index][groups == 2].mean()
                          + 0.5 * token_losses[index][groups == 3].mean())
            active.append(True)
        else:
            raise MaskError("loss groups disagree with record kind")
    return torch.stack(losses), torch.tensor(active, dtype=torch.bool, device=token_losses.device)


def record_losses(logits: Any, labels: Any, group_ids: Any, kinds: list[str], *,
                  token_chunk_size: int = 32) -> tuple[Any, Any]:
    """Return per-record losses and active-record mask, with the causal shift once.

    Code: mean target-token CE. Process: .5*mean(action)+.5*mean(grounds).
    A completely masked record is defensive zero loss; one missing process part
    is an error, never a renormalization of the surviving part.
    """
    import torch
    import torch.nn.functional as functional
    if logits.ndim != 3 or labels.shape != group_ids.shape or logits.shape[:2] != labels.shape:
        raise MaskError("incompatible logits/label/group shapes")
    if len(kinds) != labels.shape[0] or torch.any(labels[:, 0] != IGNORE_INDEX):
        raise MaskError("invalid batch kinds or unshiftable first label")
    shifted_labels, shifted_groups = labels[:, 1:], group_ids[:, 1:]
    if torch.any((shifted_labels == IGNORE_INDEX) != (shifted_groups == 0)):
        raise MaskError("label and group masks disagree")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite logits")
    if type(token_chunk_size) is not int or token_chunk_size <= 0:
        raise MaskError("positive token chunk size required")
    # Compatibility helper for callers that already own logits. Real HF training
    # uses HFBackend.training_losses, which avoids creating this full tensor.
    flat_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    flat_labels = shifted_labels.reshape(-1)
    chunks = [functional.cross_entropy(flat_logits[start:start + token_chunk_size].float(),
                                       flat_labels[start:start + token_chunk_size],
                                       ignore_index=IGNORE_INDEX, reduction="none")
              for start in range(0, len(flat_labels), token_chunk_size)]
    ce = torch.cat(chunks).reshape(shifted_labels.shape)
    return reduce_record_losses(ce, shifted_groups, kinds, zero_source=logits)
