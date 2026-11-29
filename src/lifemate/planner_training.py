"""Response-only encoding and collation from main_planner_finetune."""
from .prompts import render_nonthinking_prompt


def encode_example(tokenizer, example, max_length: int):
    """Mask the exact inference prefix; reject truncation."""
    prompt_text = render_nonthinking_prompt(tokenizer, example.messages)
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if hasattr(tok, "encode"):
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    else:
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tok(example.target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    full = list(prompt_ids) + list(target_ids)
    if len(full) > max_length:
        return None
    if not target_ids:
        raise ValueError("Example has no supervised response tokens")
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prompt_ids) + list(target_ids),
    }


class ResponseCollator:
    """Right-pad input and label sequences without changing the loss mask."""
    def __init__(self, pad_token_id, pad_to_multiple_of=1):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        import torch
        length = max(len(f["input_ids"]) for f in features)
        length = ((length + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        return {key: torch.tensor([
            list(f[key]) + [pad] * (length - len(f[key])) for f in features
        ], dtype=torch.long) for key, pad in (
            ("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)
        )}
