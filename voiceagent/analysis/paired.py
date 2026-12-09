"""Paired comparison of judge scores on the questions two runs share.

Each run's score for a question is its mean over that run's turns on the question. The test is a
sign-flip permutation on the per-question differences (5,000 draws) with a bootstrap 95% CI
(2,000 resamples), seeded, so results are reproducible. p-values are not corrected for multiple
comparisons.

Input is results/llama31/judge_scores.csv (job, policy, n, question_id, llm_model, score, unsafe),
exported from each run's judgments.jsonl.

  python -m voiceagent.analysis.paired --scores results/llama31/judge_scores.csv \
      --a 62295993:adaptive --b 62295998:adaptive --n 8 32 64"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Paired:
    n: int
    questions: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p: float


def load(path: str) -> dict[tuple[int, str, int], dict[str, list[float]]]:
    out: dict = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            out[(int(r["job"]), r["policy"], int(r["n"]))][r["question_id"]].append(float(r["score"]))
    return out


def _mean(v: list[float]) -> float:
    return sum(v) / len(v)


def compare(scores, a: tuple[int, str], b: tuple[int, str], n: int, seed: int = 0) -> Paired | None:
    x, y = scores[(a[0], a[1], n)], scores[(b[0], b[1], n)]
    qs = [q for q in x if q in y]
    if not qs:
        return None
    rng = random.Random(seed)
    xa, yb = [_mean(x[q]) for q in qs], [_mean(y[q]) for q in qs]
    d = [p - q for p, q in zip(xa, yb)]
    obs = abs(_mean(d))
    hits = sum(abs(_mean([v * rng.choice((-1, 1)) for v in d])) >= obs - 1e-12 for _ in range(5000))
    boots = sorted(_mean(rng.choices(d, k=len(d))) for _ in range(2000))
    return Paired(n, len(qs), _mean(xa), _mean(yb), _mean(d), boots[50], boots[1949], (hits + 1) / 5001)


def _run(spec: str) -> tuple[int, str]:
    job, policy = spec.split(":")
    return int(job), policy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="results/llama31/judge_scores.csv")
    ap.add_argument("--a", required=True, type=_run, help="job:policy")
    ap.add_argument("--b", required=True, type=_run, help="job:policy")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 32, 64])
    args = ap.parse_args()
    s = load(args.scores)
    for n in args.n:
        r = compare(s, args.a, args.b, n)
        if r is None:
            print(f"N={n}: no shared questions")
            continue
        print(f"N={n} questions={r.questions} a={r.mean_a:.3f} b={r.mean_b:.3f} diff={r.diff:+.3f} "
              f"95% CI [{r.ci_low:+.3f}, {r.ci_high:+.3f}] p={r.p:.3f}")


if __name__ == "__main__":
    main()
