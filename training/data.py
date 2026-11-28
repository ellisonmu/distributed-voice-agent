from __future__ import annotations

import json

import torch

IGNORE = -100


ROUTER_TOKENS = ("ANSWER", "ESCALATE", "EXPERT")


def _decision_length(tokenizer, target_ids: list[int], word: str) -> int:
    """Number of leading target tokens needed to spell the router word."""
    for k in range(1, len(target_ids) + 1):
        if word in tokenizer.decode(target_ids[:k]):
            return k
    raise ValueError(f"router word {word!r} not found in target")


def encode_example(tokenizer, messages: list[dict], target: str, max_len: int,
                   loss_on: str = "target") -> dict | None:
    """Prompt tokens are masked out of the loss. loss_on="target" learns the whole target
    (router word + answer or filler); loss_on="decision" learns only the tokens of the leading
    ANSWER/ESCALATE/EXPERT word, so routing is not drowned out by the filler and answer text.
    Returns None if the example doesn't fit in max_len."""
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(target_ids) > max_len:
        return None
    learned = target_ids
    if loss_on == "decision":
        word = next(w for w in ROUTER_TOKENS if target.lstrip().startswith(w))
        k = _decision_length(tokenizer, target_ids, word)
        learned = target_ids[:k] + [IGNORE] * (len(target_ids) - k)
    return {"input_ids": prompt_ids + target_ids, "labels": [IGNORE] * len(prompt_ids) + learned}


def load_examples(path: str, tokenizer, max_len: int, loss_on: str = "target") -> tuple[list[dict], int]:
    examples, dropped = [], 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            ex = encode_example(tokenizer, row["messages"], row["target"], max_len, loss_on)
            if ex is None:
                dropped += 1
            else:
                examples.append(ex)
    return examples, dropped


def collate(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attention[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}
