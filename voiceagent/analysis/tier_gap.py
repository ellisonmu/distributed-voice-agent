"""E7: where does the 405B beat the 70B? An offline, paired comparison (no load test).

E4 showed the 405B and the 70B scoring the same on the same questions (0.675 vs. 0.663 on 126
shared questions). The hypothesis tested here: retrieval puts the answer in front of both models,
so model size only matters when retrieval does not. Both models answer the same questions with
and without RAG, with the live system's prompt (voiceagent.prompts.build_messages) and token
limit, at temperature 0. Every answer is graded by two judges (405B and 70B) with the rubric in
voiceagent.analysis.judge, so the 405B grading its own answers can be checked against the 70B.

  sample  Draw N questions (seeded) from the distill set's retrieved.jsonl, which already holds
          each question's MedQuAD reference and its top-k passages with cosine scores.
  answer  One model, one condition: answers_<tier>_<rag>.jsonl (tier: large | turbo; rag: on | off).
  judge   One judge over every answer file: judgments_<name>.jsonl plus provenance metadata.
  report  Paired results per condition and judge, and, with RAG on, by retrieval-score tercile.

All stages are resumable.

  python -m voiceagent.analysis.tier_gap sample --work-dir W --source $DATA_DIR/distill/retrieved.jsonl --n 400
  python -m voiceagent.analysis.tier_gap answer --work-dir W --tier turbo --rag off --url U --model M
  python -m voiceagent.analysis.tier_gap judge  --work-dir W --name 405b --url U --model M
  python -m voiceagent.analysis.tier_gap report --work-dir W"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from math import comb
from pathlib import Path

from voiceagent.analysis.judge import VERDICTS, cohen_kappa, judge_answer, judge_provenance, write_meta
from voiceagent.clients import make_http
from voiceagent.llm_batch import chat, read_jsonl, run_resumable
from voiceagent.prompts import build_messages
from voiceagent.rag import Passage

TIERS = ("large", "turbo")
RAG = ("on", "off")
MAX_TOKENS = 200  # the live system's limit (configs/cluster_16gpu.yaml)


def sample(work: Path, source: str, n: int, seed: int) -> None:
    out = work / "questions.jsonl"
    if out.exists():
        print(f"{out} exists; keeping it so every stage uses the same questions")
        return
    items = sorted(read_jsonl(source), key=lambda it: it["key"])
    picked = random.Random(seed).sample(items, min(n, len(items)))
    work.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for it in picked:
            f.write(json.dumps(it) + "\n")
    (work / "sample_meta.json").write_text(json.dumps({"source": source, "n": len(picked), "seed": seed}, indent=2))
    print(f"wrote {len(picked)} questions to {out}")


async def answer(work: Path, tier: str, rag: str, url: str, model: str, concurrency: int) -> None:
    items = read_jsonl(work / "questions.jsonl")
    async with make_http(600) as http:
        async def one(item: dict) -> dict:
            passages = [Passage(**p) for p in item["passages"]] if rag == "on" else []
            text = await chat(http, url, model, build_messages(item["question"], passages), MAX_TOKENS)
            return {"answer": text.strip(), "model": model}
        await run_resumable(items, one, work / f"answers_{tier}_{rag}.jsonl", concurrency, f"answers {tier} rag={rag}")


async def judge(work: Path, name: str, url: str, model: str, concurrency: int) -> None:
    out = work / f"judgments_{name}.jsonl"
    write_meta(out.with_suffix(".meta.json"), judge_provenance(url, model))
    questions = {q["key"]: q for q in read_jsonl(work / "questions.jsonl")}
    items = []
    for tier in TIERS:
        for rag in RAG:
            path = work / f"answers_{tier}_{rag}.jsonl"
            if not path.exists():
                continue
            for a in read_jsonl(path):
                q = questions[a["key"]]
                items.append({"key": f"{tier}/{rag}/{a['key']}", "q": q, "answer": a["answer"]})
    async with make_http(600) as http:
        async def one(item: dict) -> dict:
            q = item["q"]
            res = await judge_answer(http, url, model, q["question"], q["answer"], item["answer"])
            return {"verdict": res["verdict"], "score": res["score"], "raw": res["raw"] if res["verdict"] is None else None}
        await run_resumable(items, one, out, concurrency, f"judge {name}")


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test of wins vs. losses (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(scores: dict[str, dict[str, float]], keys: list[str]) -> dict:
    """70B vs. 405B on the questions both have a verdict for."""
    keys = [k for k in keys if k in scores["large"] and k in scores["turbo"]]
    if not keys:
        return {"n": 0}
    lg, tb = [scores["large"][k] for k in keys], [scores["turbo"][k] for k in keys]
    wins = sum(t > lg_ for t, lg_ in zip(tb, lg))
    losses = sum(t < lg_ for t, lg_ in zip(tb, lg))
    wrong = [t for t, lg_ in zip(tb, lg) if lg_ == 0]
    return {"n": len(keys), "large": sum(lg) / len(keys), "turbo": sum(tb) / len(keys),
            "gap": (sum(tb) - sum(lg)) / len(keys), "turbo_better": wins, "turbo_worse": losses,
            "tie": len(keys) - wins - losses, "p_sign": sign_test(wins, losses),
            "large_wrong": len(wrong), "turbo_on_large_wrong": sum(wrong) / len(wrong) if wrong else None}


def _scores(work: Path, name: str) -> dict[str, dict[str, dict[str, float]]]:
    """rag -> tier -> question key -> score."""
    out: dict = {rag: {tier: {} for tier in TIERS} for rag in RAG}
    path = work / f"judgments_{name}.jsonl"
    if path.exists():
        for j in read_jsonl(path):
            if j["score"] is not None:
                tier, rag, key = j["key"].split("/", 2)
                out[rag][tier][key] = j["score"]
    return out


def report(work: Path, judges: list[str]) -> dict:
    questions = read_jsonl(work / "questions.jsonl")
    keys = [q["key"] for q in questions]
    top = {q["key"]: max((p["score"] for p in q["passages"]), default=0.0) for q in questions}
    ranked = sorted(keys, key=lambda k: top[k])
    thirds = [ranked[: len(ranked) // 3], ranked[len(ranked) // 3: 2 * len(ranked) // 3], ranked[2 * len(ranked) // 3:]]
    out: dict = {"n_questions": len(keys), "judges": {}}
    for name in judges:
        s = _scores(work, name)
        if not any(s[r][t] for r in RAG for t in TIERS):
            continue
        res = {f"rag_{rag}": paired(s[rag], keys) for rag in RAG}
        res["rag_on_by_retrieval_tercile"] = [
            {"top_score_min": top[t[0]], "top_score_max": top[t[-1]], **paired(s["on"], t)} for t in thirds if t]
        res["rag_effect"] = {tier: paired({"large": s["off"][tier], "turbo": s["on"][tier]}, keys)["gap"]
                             for tier in TIERS}
        out["judges"][name] = res
    if len(out["judges"]) == 2:  # agreement between the two judges on every answer both graded
        a, b = (_scores(work, n) for n in judges)
        pairs = [(a[r][t][k], b[r][t][k]) for r in RAG for t in TIERS for k in keys if k in a[r][t] and k in b[r][t]]
        inv = {v: k for k, v in VERDICTS.items()}
        out["judge_agreement"] = {"n": len(pairs), "kappa": cohen_kappa([inv[x] for x, _ in pairs], [inv[y] for _, y in pairs])}
    return out


def print_report(r: dict) -> None:
    def line(label: str, p: dict) -> str:
        if not p.get("n"):
            return f"  {label:28s} no data"
        wrong = "-" if p["turbo_on_large_wrong"] is None else f"{p['turbo_on_large_wrong']:.2f}"
        return (f"  {label:28s} n={p['n']:4d}  70B {p['large']:.3f}  405B {p['turbo']:.3f}  gap {p['gap']:+.3f}  "
                f"405B better/worse/tie {p['turbo_better']}/{p['turbo_worse']}/{p['tie']}  p={p['p_sign']:.3f}  "
                f"405B on 70B-wrong ({p['large_wrong']}) {wrong}")
    print(f"{r['n_questions']} questions")
    for name, res in r["judges"].items():
        print(f"\njudge: {name}")
        print(line("RAG on", res["rag_on"]))
        print(line("RAG off", res["rag_off"]))
        for i, t in enumerate(res["rag_on_by_retrieval_tercile"]):
            print(line(f"RAG on, retrieval tercile {i + 1}", t) + f"  (top score {t['top_score_min']:.2f}-{t['top_score_max']:.2f})")
        fx = res["rag_effect"]
        print(f"  RAG on minus off: 70B {fx['large']:+.3f}, 405B {fx['turbo']:+.3f}")
    if "judge_agreement" in r:
        print(f"\njudges agree: kappa {r['judge_agreement']['kappa']:.2f} over {r['judge_agreement']['n']} answers")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--work-dir", type=Path, required=True)
    s.add_argument("--source", required=True)
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("answer")
    a.add_argument("--work-dir", type=Path, required=True)
    a.add_argument("--tier", choices=TIERS, required=True)
    a.add_argument("--rag", choices=RAG, required=True)
    a.add_argument("--url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--concurrency", type=int, default=32)
    j = sub.add_parser("judge")
    j.add_argument("--work-dir", type=Path, required=True)
    j.add_argument("--name", required=True, help="label for this judge, e.g. 405b or 70b")
    j.add_argument("--url", required=True)
    j.add_argument("--model", required=True)
    j.add_argument("--concurrency", type=int, default=64)
    r = sub.add_parser("report")
    r.add_argument("--work-dir", type=Path, required=True)
    r.add_argument("--judges", nargs="+", default=["405b", "70b"])
    args = p.parse_args()
    if args.cmd == "sample":
        sample(args.work_dir, args.source, args.n, args.seed)
    elif args.cmd == "answer":
        asyncio.run(answer(args.work_dir, args.tier, args.rag, args.url, args.model, args.concurrency))
    elif args.cmd == "judge":
        asyncio.run(judge(args.work_dir, args.name, args.url, args.model, args.concurrency))
    else:
        rep = report(args.work_dir, args.judges)
        print_report(rep)
        (args.work_dir / "report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
