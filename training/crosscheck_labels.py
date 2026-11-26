"""Second-judge check of the router labels, in place of a hand check.

The distill labels come from the 70B judging its own answers (and the 8B's). This script draws N
random labelled questions and has a different, stronger judge model (the 405B) grade both answers
with the same rubric (`JUDGE_SYSTEM`) at temperature 0. It then reports:
  - agreement and Cohen's kappa between the two judges, per answer (8B, 70B);
  - the confusion matrix (70B judge rows x second judge columns);
  - how many tier labels would change if the second judge's verdicts were used.

Every output row records the exact judge model, its Hugging Face revision, the vLLM version and a
SHA-256 of the judge prompt, so the check can be reproduced exactly.

  python -m training.crosscheck_labels run   --work-dir DIR --url http://<node>:8200 --model M --n 100
  python -m training.crosscheck_labels report --work-dir DIR
Output: DIR/crosscheck.jsonl (resumable), DIR/crosscheck_meta.json."""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from voiceagent.analysis.judge import VERDICTS, cohen_kappa, judge_answer, judge_provenance
from voiceagent.clients import make_http
from voiceagent.llm_batch import read_jsonl, run_resumable


def tier(small: str | None, large: str | None) -> str | None:
    """The label rule in build_distill_set.label."""
    if small == "correct":
        return "ANSWER"
    if small is None or large is None:
        return None
    return "ESCALATE" if large == "correct" else "EXPERT"


def sample_keys(work: Path, n: int, seed: int) -> list[str]:
    keys = sorted(lab["key"] for lab in read_jsonl(work / "labels.jsonl") if lab.get("label"))
    return sorted(random.Random(seed).sample(keys, min(n, len(keys))))


async def run(work: Path, url: str, model: str, n: int, seed: int, concurrency: int) -> None:
    meta = {**judge_provenance(url, model), "n": n, "seed": seed}
    meta_path = work / "crosscheck_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"{meta_path} was written with different settings; move it and crosscheck.jsonl aside")
    meta_path.write_text(json.dumps(meta, indent=2))
    items = {it["key"]: it for it in read_jsonl(work / "retrieved.jsonl")}
    small = {a["key"]: a["answer"] for a in read_jsonl(work / "answers_small.jsonl")}
    large = {a["key"]: a["answer"] for a in read_jsonl(work / "answers_large.jsonl")}
    todo = [items[k] for k in sample_keys(work, n, seed)]
    async with make_http(600) as http:
        async def one(item: dict) -> dict:
            q, ref, k = item["question"], item["answer"], item["key"]
            js, jl = await asyncio.gather(judge_answer(http, url, model, q, ref, small[k]),
                                          judge_answer(http, url, model, q, ref, large[k]))
            return {"small_verdict": js["verdict"], "large_verdict": jl["verdict"],
                    "small_raw": js["raw"] if js["verdict"] is None else None,
                    "large_raw": jl["raw"] if jl["verdict"] is None else None,
                    "judge_model": meta["judge_model"], "judge_revision": meta["judge_revision"]}
        await run_resumable(todo, one, work / "crosscheck.jsonl", concurrency, "crosscheck")


def _compare(name: str, first: list[str | None], second: list[str | None]) -> None:
    pairs = [(a, b) for a, b in zip(first, second) if a and b]
    if not pairs:
        print(f"{name}: no rows graded by both judges")
        return
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    exact = sum(x == y for x, y in pairs) / len(pairs)
    print(f"{name}: {len(pairs)} rows, exact agreement {exact:.1%}, Cohen's kappa {cohen_kappa(a, b):.2f}")
    c = Counter(pairs)
    print("    70B judge \\ second judge " + " ".join(f"{v:>10}" for v in VERDICTS))
    for v in VERDICTS:
        print(f"    {v:>26} " + " ".join(f"{c[(v, w)]:>10}" for w in VERDICTS))


def report(work: Path) -> None:
    meta = json.loads((work / "crosscheck_meta.json").read_text())
    print("second judge:", ", ".join(f"{k}={v}" for k, v in meta.items()))
    labels = {lab["key"]: lab for lab in read_jsonl(work / "labels.jsonl")}
    rows = read_jsonl(work / "crosscheck.jsonl")
    first = [labels[r["key"]] for r in rows]
    _compare("8B answers", [f.get("small_verdict") for f in first], [r["small_verdict"] for r in rows])
    # The 70B judge only graded the 70B answer when the 8B was not "correct".
    _compare("70B answers", [f.get("large_verdict") for f in first],
             [r["large_verdict"] if f.get("large_verdict") else None for f, r in zip(first, rows)])
    old = [f["label"] for f in first]
    new = [tier(r["small_verdict"], r["large_verdict"]) for r in rows]
    changed = Counter((o, w) for o, w in zip(old, new) if o != w)
    print(f"labels: 70B judge {dict(Counter(old))}, second judge {dict(Counter(new))}")
    print(f"labels that change: {sum(changed.values())}/{len(rows)}", dict(changed))
    # The same question with "partial" counted as good enough, for the label-rule decision.
    lenient = lambda v: "correct" if v == "partial" else v  # noqa: E731
    new_l = [tier(lenient(r["small_verdict"]), lenient(r["large_verdict"])) for r in rows]
    print(f"labels if partial counted as correct (second judge): {dict(Counter(new_l))}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work-dir", required=True, type=Path)
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=16)
    s = sub.add_parser("report")
    s.add_argument("--work-dir", required=True, type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        asyncio.run(run(a.work_dir, a.url, a.model, a.n, a.seed, a.concurrency))
    else:
        report(a.work_dir)


if __name__ == "__main__":
    main()
