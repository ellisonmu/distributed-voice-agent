"""One chart per slide for the Llama 3.1 results, read only from files in this repo.

  python figuresForExperiments/slide_charts.py            # writes figuresForExperiments/output_slides/

Inputs (results/llama31/ unless noted):
  e4_policies_62295993.csv      E4 latency and quality by policy; adaptive rows are also the E2 "RAG on",
                                E5 default and E6 16-GPU reference
  e2_rag_off_62295994.csv       E2 RAG off
  e5_*_6229599{5,6,7}.csv       E5 layouts
  e6_8gpu_62295998.csv          E6 8 GPUs
  judge_scores.csv              per-question 405B judge scores, for the paired E6 comparison
  router_eval_62295991.csv      routing accuracy, base vs fine-tuned 8B
  ../gpu_hours_ellisonm.csv     GPU-hours by experiment (sacct, GPUs x wall time)

Quality is the 405B judge mean (correct 1, partial 0.5, incorrect 0). E6 uses questions answered in
both runs; the others are per-run means."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voiceagent.analysis.paired import compare, load  # noqa: E402

R = ROOT / "results" / "llama31"
OUT = Path(__file__).resolve().parent / "output_slides"
N = [8, 32, 64]
X = [0, 1, 2]
HI, DK, G1, G2, G3 = "#C2410C", "#1F2937", "#6B7280", "#A3A3A3", "#2563EB"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def rows(name: str) -> list[dict]:
    with open(R / name) as f:
        return list(csv.DictReader(f))


def col(name: str, policy: str, key: str, ns=N) -> list[float]:
    by = {int(r["n"]): float(r[key]) for r in rows(name) if r["policy"] == policy}
    return [by[n] for n in ns]


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def lines(ax, series) -> None:
    """series: (label, values, color, width[, label y-offset in points])"""
    for lab, v, c, lw, *dy in series:
        ax.plot(X, v, "-o", color=c, lw=lw, ms=6)
        ax.annotate(lab, (2, v[-1]), xytext=(10, dy[0] if dy else 0), textcoords="offset points",
                    va="center", color=c, fontsize=14, fontweight="bold" if c == HI else "normal")
    ax.set_xticks(X, [str(n) for n in N])
    ax.set_xlabel("concurrent callers")
    ax.set_xlim(-0.15, 2.15)


def two_panel(name, left, right, lt, rt, ly, ry):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    for ax, s, yl, lim in [(a, left, ly, (0.5, 0.85)), (b, right, ry, (0, 6))]:
        lines(ax, s)
        ax.set_ylabel(yl)
        ax.set_ylim(*lim)
    a.set_title(lt, loc="left", fontweight="bold")
    b.set_title(rt, loc="left", fontweight="bold")
    fig.tight_layout(w_pad=4)
    save(fig, name)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    e4 = "e4_policies_62295993.csv"

    # E4 latency: p95 time to first audio, log scale
    fig, ax = plt.subplots(figsize=(9, 5.6))
    lines(ax, [("Always 405B", col(e4, "always_turbo", "ttfa_p95"), DK, 2),
               ("Adaptive, no filler", col(e4, "adaptive_no_filler", "ttfa_p95"), G1, 2),
               ("Always 70B", col(e4, "always_large", "ttfa_p95"), G2, 2),
               ("Always 8B", col(e4, "always_small", "ttfa_p95"), G3, 2, -9),
               ("Adaptive", col(e4, "adaptive", "ttfa_p95"), HI, 3.2, 9)])
    ax.set_yscale("log")
    t = [0.5, 1, 2, 5, 10, 20, 40]
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{x:g} s" for x in t]))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_ylim(0.6, 50)
    ax.axhline(1, color=HI, lw=1, ls=":")
    ax.set_ylabel("time to first audio, p95")
    save(fig, "e4_latency")

    # E4 quality
    fig, ax = plt.subplots(figsize=(9, 5.6))
    lines(ax, [("Always 405B", col(e4, "always_turbo", "quality"), DK, 2),
               ("Always 70B", col(e4, "always_large", "quality"), G2, 2, -10),
               ("Always 8B", col(e4, "always_small", "quality"), G3, 2),
               ("Adaptive", col(e4, "adaptive", "quality"), HI, 3.2, 10)])
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("mean judge score (0-1)")
    save(fig, "e4_quality")

    # E4 throughput: completed turns per minute
    fig, ax = plt.subplots(figsize=(9, 5.6))
    lines(ax, [("Always 8B", col(e4, "always_small", "turns_per_min"), G3, 2, 8),
               ("Always 70B", col(e4, "always_large", "turns_per_min"), G2, 2, 4),
               ("Adaptive, no filler", col(e4, "adaptive_no_filler", "turns_per_min"), G1, 2, -9),
               ("Adaptive", col(e4, "adaptive", "turns_per_min"), HI, 3.2, 9),
               ("Always 405B", col(e4, "always_turbo", "turns_per_min"), DK, 2)])
    ax.set_ylim(0, 170)
    ax.set_ylabel("throughput (turns per minute)")
    save(fig, "e4_throughput")

    # E6: paired quality on shared questions, and answer start
    s = load(str(R / "judge_scores.csv"))
    pr = [compare(s, (62295993, "adaptive"), (62295998, "adaptive"), n) for n in N]
    two_panel("e6",
              [("8 GPUs", [p.mean_b for p in pr], G1, 2), ("16 GPUs", [p.mean_a for p in pr], HI, 3.2)],
              [("8 GPUs", col("e6_8gpu_62295998.csv", "adaptive", "ttsa_p95"), G1, 2),
               ("16 GPUs", col(e4, "adaptive", "ttsa_p95"), HI, 3.2)],
              "Quality", "Cost: slower answers", "judge score, matched questions", "answer start, p95 (s)")
    for p in pr:
        print(f"E6 N={p.n}: {p.mean_b:.3f} -> {p.mean_a:.3f}, diff {p.diff:+.3f}, "
              f"CI [{p.ci_low:+.3f}, {p.ci_high:+.3f}], p={p.p:.3f}, {p.questions} questions")

    # E2: RAG off vs on
    off = "e2_rag_off_62295994.csv"
    two_panel("e2",
              [("RAG off", col(off, "adaptive", "quality"), G1, 2), ("RAG on", col(e4, "adaptive", "quality"), HI, 3.2)],
              [("RAG off", col(off, "adaptive", "ttsa_p95"), G1, 2), ("RAG on", col(e4, "adaptive", "ttsa_p95"), HI, 3.2)],
              "Quality", "Answer delay", "mean judge score", "answer start, p95 (s)")

    # E5: answer start p95 at 32 callers, one bar per layout
    e5 = [("One 8B copy instead of three", "e5_one_small_replica_62295997.csv", DK),
          ("405B TP=2 x PP=4", "e5_405b_tp2pp4_62295996.csv", HI),
          ("70B on 2 GPUs (TP=2)", "e5_70b_tp2_62295995.csv", G2),
          ("Default\n70B TP=4, 405B TP=4xPP=2", e4, G2)]
    v = [col(f, "adaptive", "ttsa_p95", [32])[0] for _, f, _ in e5]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh([l for l, _, _ in e5], v, color=[c for _, _, c in e5], height=0.55)
    ax.grid(axis="y", visible=False)
    for i, x in enumerate(v):
        ax.text(x + 0.12, i, f"{x:.1f} s", va="center", fontsize=14)
    ax.set_xlabel("answer start, p95, 32 callers")
    ax.set_xlim(0, 10)
    save(fig, "e5")

    # Router accuracy
    rr = rows("router_eval_62295991.csv")
    acc = [100 * float(r["accuracy"]) for r in rr]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.bar(["Base 8B", "Fine-tuned 8B"], acc, color=[G2, HI], width=0.55)
    ax.grid(axis="x", visible=False)
    for i, x in enumerate(acc):
        ax.text(i, x + 1.5, f"{x:.1f}%", ha="center", fontsize=16, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"routing accuracy, {rr[0]['questions']} held-out questions")
    save(fig, "router")

    # GPU-hours by experiment (both model generations summed); bring-up last
    with open(ROOT / "results" / "gpu_hours_ellisonm.csv") as f:
        g = [(r["category"], float(r["gpu_hours_llama33"]) + float(r["gpu_hours_llama31"])) for r in csv.DictReader(f)]
    g = sorted([r for r in g if not r[0].startswith("Bring")], key=lambda r: -r[1]) + [r for r in g if r[0].startswith("Bring")]
    g = g[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh([r[0] for r in g], [r[1] for r in g], height=0.6,
            color=[G2 if r[0].startswith("Bring") else HI for r in g])
    ax.grid(axis="y", visible=False)
    for i, r in enumerate(g):
        ax.text(r[1] + 0.4, i, f"{r[1]:.1f}", va="center", fontsize=13)
    ax.set_xlabel("GPU-hours (GPUs x wall time, sacct)")
    ax.set_xlim(0, 40)
    save(fig, "gpu_hours")
    print(f"GPU-hours total {sum(r[1] for r in g):.1f}; wrote {OUT}")


if __name__ == "__main__":
    main()
