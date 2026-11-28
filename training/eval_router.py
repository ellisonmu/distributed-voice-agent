"""Routing accuracy on the held-out router set (Task 4): sends each val.jsonl prompt (system +
user, the answer left out) to a served model, reads the leading ANSWER/ESCALATE/EXPERT token
the same way the live pipeline does (voiceagent.text.RouterHead), and compares it with the
405B-judged label.

    python -m training.eval_router run --url http://host:8001 --model router_fsdp \\
        --data val.jsonl --out router_eval/router_fsdp.jsonl
    python -m training.eval_router report router_eval/*.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from voiceagent.text import ROUTER_TOKENS, RouterHead

CLASSES = (*ROUTER_TOKENS, "UNKNOWN")


def decision(text: str) -> str:
    head = RouterHead()
    head.feed(text)
    return head.decision or "UNKNOWN"


def _ask(client: httpx.Client, url: str, model: str, messages: list[dict]) -> str:
    r = client.post(f"{url}/v1/chat/completions", json={
        "model": model, "messages": messages, "max_tokens": 8, "temperature": 0.0})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def run(a: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in open(a.data)]
    prompts = [[m for m in r["messages"] if m["role"] != "assistant"] for r in rows]
    with httpx.Client(timeout=120) as client, ThreadPoolExecutor(a.concurrency) as pool:
        raws = list(pool.map(lambda m: _ask(client, a.url, a.model, m), prompts))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r, raw in zip(rows, raws):
            f.write(json.dumps({"key": r["key"], "label": r["label"], "model": a.model,
                                "raw": raw, "pred": decision(raw)}) + "\n")
    print(f"wrote {len(rows)} predictions to {a.out}")


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(r["pred"] == r["label"] for r in rows)
    # The scheduler treats ESCALATE and EXPERT alike up to the tier choice, so also report the
    # coarser answer-here vs. send-up split.
    coarse = sum((r["pred"] == "ANSWER") == (r["label"] == "ANSWER") for r in rows)
    f1 = []
    for c in ROUTER_TOKENS:
        tp = sum(r["pred"] == c and r["label"] == c for r in rows)
        fp = sum(r["pred"] == c and r["label"] != c for r in rows)
        fn = sum(r["pred"] != c and r["label"] == c for r in rows)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"n": n, "accuracy": correct / n, "answer_vs_up_accuracy": coarse / n,
            "macro_f1": sum(f1) / len(f1), "pred_counts": dict(Counter(r["pred"] for r in rows)),
            "confusion": {lab: {p: sum(r["label"] == lab and r["pred"] == p for r in rows) for p in CLASSES}
                          for lab in ROUTER_TOKENS}}


def report(a: argparse.Namespace) -> None:
    out = {}
    for path in a.preds:
        rows = [json.loads(line) for line in open(path)]
        s = out[rows[0]["model"]] = summarize(rows)
        print(f"\n== {rows[0]['model']} (n={s['n']})")
        print(f"accuracy {s['accuracy']:.1%}   answer-vs-send-up {s['answer_vs_up_accuracy']:.1%}   "
              f"macro F1 {s['macro_f1']:.3f}")
        print("label \\ pred " + " ".join(f"{c:>9s}" for c in CLASSES))
        for lab, row in s["confusion"].items():
            print(f"{lab:12s} " + " ".join(f"{row[c]:9d}" for c in CLASSES))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--concurrency", type=int, default=16)
    r.set_defaults(fn=run)
    s = sub.add_parser("report")
    s.add_argument("preds", nargs="+")
    s.add_argument("--out")
    s.set_defaults(fn=report)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
