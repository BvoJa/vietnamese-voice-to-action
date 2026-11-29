"""Caller semantic weights and target-only causal cross-entropy.

Fast tokenizers use character-offset overlap. Slow byte-BPE tokenizers use
exact UTF-8 byte overlap, verified by reconstructing the original target.
JSON string delimiters and container punctuation are structural; escaped
string contents retain their semantic role. No tokenizer mismatch is ignored.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class SemanticWeights:
    action: float = 2.0
    tool: float = 2.0
    argument_key: float = 1.5
    argument_value: float = 2.0
    syntax: float = 0.75
    eos: float = 1.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} weight must be finite and positive")


@dataclass(frozen=True)
class SemanticSpan:
    start: int
    end: int
    role: str


def action_spans(target: str) -> list[SemanticSpan]:
    """Reconstruct the builder's exact JSON serialization from its gold object."""
    action = json.loads(target)
    if not isinstance(action, dict) or action.get("action") not in {"call", "ask", "finish", "need_app"}:
        raise ValueError("expected a gold Caller JSON action")
    pieces: list[str] = []
    spans: list[SemanticSpan] = []
    position = 0

    def emit(text: str, role: str = "syntax") -> None:
        nonlocal position
        pieces.append(text)
        if text:
            spans.append(SemanticSpan(position, position + len(text), role))
            position += len(text)

    def string(value: str, role: str) -> None:
        serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
        emit('"')
        emit(serialized[1:-1], role)
        emit('"')

    def value(item: Any, role: str, key_role: str = "syntax") -> None:
        if isinstance(item, dict):
            emit("{")
            for index, (key, child) in enumerate(item.items()):
                if index:
                    emit(",")
                string(key, key_role)
                emit(":")
                value(child, role, key_role)
            emit("}")
        elif isinstance(item, list):
            emit("[")
            for index, child in enumerate(item):
                if index:
                    emit(",")
                value(child, role, key_role)
            emit("]")
        elif isinstance(item, str):
            string(item, role)
        else:
            emit(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")), role)

    emit("{")
    for index, (key, item) in enumerate(action.items()):
        if index:
            emit(",")
        string(key, "syntax")
        emit(":")
        if key == "arguments":
            value(item, "argument_value", "argument_key")
        elif key == "params":
            # ask.params lists argument names, not their values.
            value(item, "argument_key", "argument_key")
        else:
            role = "action" if key == "action" else "tool" if key in {"tool", "app"} else "syntax"
            value(item, role)
    emit("}")
    if "".join(pieces) != target:
        raise ValueError("gold target differs from the existing compact JSON serialization")
    return spans


def _overlap_weights(offsets, spans: list[SemanticSpan], weights: SemanticWeights) -> list[float]:
    result = []
    for start, end in offsets:
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= spans[-1].end:
            raise ValueError(f"unreliable target token offset: {(start, end)}")
        weighted = sum(
            max(0, min(end, span.end) - max(start, span.start)) * getattr(weights, span.role)
            for span in spans
        )
        token_weight = weighted / (end - start)
        if not math.isfinite(token_weight) or token_weight <= 0:
            raise ValueError("invalid semantic target token weight")
        result.append(token_weight)
    return result


def target_token_weights(target: str, target_ids: list[int], tokenizer,
                         weights: SemanticWeights = SemanticWeights()) -> list[float]:
    """Align weights with the exact target IDs already selected for training."""
    spans = action_spans(target)
    try:
        encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded.get("offset_mapping")
    except (NotImplementedError, TypeError):
        encoded, offsets = None, None
    if encoded is not None and list(encoded["input_ids"]) != list(target_ids):
        raise ValueError("offset tokenizer changed the actual gold target token IDs")
    if offsets is not None:
        if len(offsets) != len(target_ids):
            raise ValueError("target token/offset lengths differ")
        # Byte-level tokenizers may give several tokens the same character span.
        # Every source character must still be covered, in source order.
        covered = 0
        previous_start = 0
        for start, end in offsets:
            if start < previous_start or start > covered or end <= start or end > len(target):
                raise ValueError("unreliable or incomplete target offsets")
            previous_start, covered = start, max(covered, end)
        if covered != len(target):
            raise ValueError("target offsets do not cover the original JSON")
        return _overlap_weights(offsets, spans, weights)

    # Safe alternative for slow Qwen/GPT-style byte-BPE tokenizers. This also
    # handles Vietnamese characters split across several byte tokens.
    decoder = getattr(tokenizer, "byte_decoder", None)
    if decoder is None or not hasattr(tokenizer, "convert_ids_to_tokens"):
        raise ValueError("SW-CE needs reliable offsets or a verified byte-BPE decoder")
    try:
        tokens = tokenizer.convert_ids_to_tokens(list(target_ids))
        chunks = [bytes(decoder[character] for character in token) for token in tokens]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("cannot reconstruct gold target bytes") from exc
    if len(chunks) != len(target_ids) or b"".join(chunks) != target.encode("utf-8"):
        raise ValueError("byte-BPE tokens do not reconstruct the exact gold JSON")
    byte_positions = [0]
    for character in target:
        byte_positions.append(byte_positions[-1] + len(character.encode("utf-8")))
    byte_spans = [SemanticSpan(byte_positions[s.start], byte_positions[s.end], s.role) for s in spans]
    offsets = []
    position = 0
    for chunk in chunks:
        offsets.append((position, position + len(chunk)))
        position += len(chunk)
    return _overlap_weights(offsets, byte_spans, weights)


def build_loss_weights(target: str, target_ids: list[int], tokenizer, prompt_length: int,
                       weights: SemanticWeights = SemanticWeights()) -> list[float]:
    """target_ids includes the separately appended EOS; prompt weights are zero."""
    if prompt_length < 1 or not target_ids or target_ids[-1] != tokenizer.eos_token_id:
        raise ValueError("expected a nonempty prompt and the original appended EOS")
    token_weights = target_token_weights(target, target_ids[:-1], tokenizer, weights)
    return [0.0] * prompt_length + token_weights + [weights.eos]


def causal_swce(logits, labels, loss_weights, *, logits_to_keep: int | None = None):
    """Mean of per-example weighted causal losses, in FP32.

    Full logits use the normal one-position causal shift. Tail logits retain
    T+1 positions, beginning with the last prompt logit, to predict all T labels.
    """
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or labels.ndim != 2 or labels.shape != loss_weights.shape:
        raise ValueError("invalid logits, labels or loss_weights shapes")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits and labels batch sizes differ")
    if not torch.isfinite(loss_weights).all() or (loss_weights < 0).any():
        raise ValueError("loss weights must be finite and nonnegative")
    if (loss_weights[labels == -100] != 0).any() or (loss_weights[labels != -100] <= 0).any():
        raise ValueError("prompt/padding weights must be zero and target weights positive")
    if logits_to_keep is None:
        if logits.shape[1] != labels.shape[1]:
            raise ValueError("full logits length differs from labels")
        shifted_labels, shifted_weights = labels[:, 1:], loss_weights[:, 1:]
    else:
        if not 2 <= logits_to_keep <= labels.shape[1] or logits.shape[1] != logits_to_keep:
            raise ValueError("invalid T+1 tail logits length")
        if (labels[:, : -logits_to_keep + 1] != -100).any():
            raise ValueError("tail logits omit supervised target tokens")
        shifted_labels = labels[:, -logits_to_keep + 1 :]
        shifted_weights = loss_weights[:, -logits_to_keep + 1 :]
    shifted_logits = logits[:, :-1, :].float()
    token_loss = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)), shifted_labels.reshape(-1),
        ignore_index=-100, reduction="none",
    ).reshape_as(shifted_labels)
    valid_weights = shifted_weights.float() * (shifted_labels != -100)
    per_example = (token_loss * valid_weights).sum(dim=1) / (valid_weights.sum(dim=1) + 1e-8)
    return per_example.mean()


def collate_sft_batch(encoded, weights, indices, pad_token_id, *, device):
    """Left-pad examples so one shared target tail preserves every JSON target."""
    import torch

    width = max(len(encoded[i][0]) for i in indices)
    semantic = [weights[i] is not None for i in indices]
    if any(semantic) and not all(semantic):
        raise ValueError("Cannot mix semantic-weighted and ordinary CE examples in a microbatch")
    ids, labels, attention, loss_weights = [], [], [], []
    for i in indices:
        sequence, target = encoded[i]
        padding = width - len(sequence)
        ids.append([pad_token_id] * padding + sequence)
        labels.append([-100] * padding + target)
        attention.append([0] * padding + [1] * len(sequence))
        if all(semantic):
            loss_weights.append([0.0] * padding + weights[i])
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
        torch.tensor(attention, dtype=torch.long, device=device),
        torch.tensor(loss_weights, dtype=torch.float32, device=device) if all(semantic) else None,
    )
