"""Comparison figures for E3, E5 and E6, from the per-run summaries in results/ and the stall split
in results/stalls.csv (`python -m voiceagent.analysis.stalls ... --out results/stalls.csv`).

  e3_router_filler.png   adaptive policy by N: E4's router + generated filler, the decision-loss
                         router + fixed filler, and the base router + fixed filler
  e3_stall_split.png     decision-loss router: turns with a silence after the filler vs. a gap
                         inside the answer, by N
  e5_layouts.png         one bar per layout at 32 callers (405B TP=8 failed and is marked)
  e6_scaling.png         8 GPUs vs. 16 GPUs by N

  python -m voiceagent.analysis.compare --results results --out-dir figures

Quality error bars are an upper bound on one standard error: a score in [0, 1] with mean m has
variance at most m(1 - m), so the bar is sqrt(m(1 - m) / judged)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voiceagent.analysis.plots import INK, MARKERS, MIN_TURNS, MUTED, SERIES, SURFACE, _n_axis, _style, load_summary  # noqa: E402

E3 = [("E4: first router, generated filler", "e4_policies_62103919.csv"),
      ("Decision-loss router, fixed filler", "e3_router_decision_loss_62192063.csv"),
      ("Base router, fixed filler", "e3_router_base_62192064.csv")]
E5 = [("Default", "e3_router_decision_loss_62192063.csv"),
      ("70B TP=2", "e5_70b_tp2_62192066.csv"),
      ("405B TP=2×PP=4", "e5_405b_tp2pp4_62192068.csv"),
      ("One 8B replica", "e5_one_small_replica_62192888.csv"),
      ("405B TP=8 (2 nodes)", None)]  # job 62192067 failed during start-up
E6 = [("16 GPUs (with 405B)", "e3_router_decision_loss_62192063.csv"),
      ("8 GPUs (no 405B)", "e6_8gpu_62192065.csv")]
STALL_RUN = "logs/run-62192063"


def _adaptive(results: Path, name: str) -> list[dict]:
    rows = [r for r in load_summary([str(results / name)]) if r["policy"] == "adaptive" and (r["turns"] or 0) >= MIN_TURNS]
    return sorted(rows, key=lambda r: r["n"])


def _se(r: dict) -> float:
    m, k = r["quality"], r["judged"] or 0
    return (m * (1 - m) / k) ** 0.5 if k else 0.0


PANELS = [("ttfa_p95", "p95 time to first audio", "seconds"),
          ("ttsa_p50", "Median time to the first answer sentence", "seconds"),
          ("quality", "Judged answer quality", "mean score (0–1)")]


def _series_figure(series: list[tuple[str, list[dict]]], out: Path, title: str, deadline: float,
                   panels: list[tuple[str, str, str]] = PANELS) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor="white")
    ns = sorted({r["n"] for _, rows in series for r in rows})
    for ax, (key, sub, unit) in zip(axes, panels):
        for i, (label, rows) in enumerate(series):
            xs = [r["n"] for r in rows if r.get(key) is not None]
            ys = [r[key] for r in rows if r.get(key) is not None]
            kw = dict(color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=7, markeredgecolor=SURFACE,
                      markeredgewidth=1.5, label=label)
            if key == "quality":
                ax.errorbar(xs, ys, yerr=[_se(r) for r in rows if r.get(key) is not None], capsize=3,
                            elinewidth=1, **kw)
            else:
                ax.plot(xs, ys, **kw)
        _style(ax, "concurrent callers (N)", unit)
        _n_axis(ax, ns)
        if key == "quality":
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(bottom=0)
        if key == "ttfa_p95":
            ax.axhline(deadline, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.annotate(f"{deadline:g} s deadline", (0.01, deadline), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=MUTED)
        ax.set_title(sub, loc="left", fontsize=10.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def e3(results: Path, out: Path, deadline: float) -> None:
    _series_figure([(label, _adaptive(results, f)) for label, f in E3], out,
                   "E3: router and filler (adaptive policy, 16 GPUs)", deadline)


def e6(results: Path, out: Path, deadline: float) -> None:
    _series_figure([(label, _adaptive(results, f)) for label, f in E6], out,
                   "E6: 8 GPUs vs. 16 GPUs (adaptive policy, decision-loss router)", deadline,
                   # The two layouts differ in the tail, not the median, of the time to the answer.
                   [PANELS[0], ("ttsa_p95", "p95 time to the first answer sentence", "seconds"), PANELS[2]])


def e3_stall_split(results: Path, out: Path) -> bool:
    path = results / "stalls.csv"
    if not path.exists():
        return False
    with open(path) as f:
        rows = sorted((r for r in csv.DictReader(f) if r["run"] == STALL_RUN and int(r["turns"]) >= MIN_TURNS),
                      key=lambda r: int(r["n"]))
    if not rows:
        return False
    post = [float(r["post_filler_stalled"]) for r in rows]
    mid = [float(r["mid_answer_stalled"]) for r in rows]
    xs = range(len(rows))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="white")
    w = 0.36
    b1 = ax.bar([x - w / 2 for x in xs], post, width=w, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
                label="Silence after the filler line")
    b2 = ax.bar([x + w / 2 for x in xs], mid, width=w, color=SERIES[1], edgecolor=SURFACE, linewidth=2,
                label="Gap inside the answer")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.0%}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    _style(ax, "concurrent callers (N)", "share of turns with a silence > 150 ms")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["n"] for r in rows])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.set_title("E3: where the stalls are (decision-loss router, fixed filler)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return True


def e5(results: Path, out: Path, n: int = 32) -> None:
    layouts = []
    for label, f in E5:
        row = next((r for r in _adaptive(results, f) if r["n"] == n), None) if f else None
        layouts.append((label, row))
    panels = [("ttfa_p95", "p95 time to first audio (s)"), ("ttsa_p95", "p95 time to first answer sentence (s)"),
              ("stalled", "Turns with a silence > 150 ms"), ("quality", "Judged answer quality")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), facecolor="white", sharey=True)
    ys = list(range(len(layouts)))[::-1]
    for ax, (key, sub) in zip(axes, panels):
        _style(ax, "", "")
        ax.grid(axis="y", visible=False)
        top = max(r[key] for _, r in layouts if r and r.get(key) is not None)
        for y, (label, r) in zip(ys, layouts):
            if r is None:
                ax.annotate("failed to start", (0, y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=8.5, color=MUTED, style="italic")
                continue
            v = r[key]
            err = _se(r) if key == "quality" else 0.0
            ax.barh(y, v, height=0.6, color=SERIES[0] if label == "Default" else SERIES[4],
                    edgecolor=SURFACE, linewidth=2,
                    xerr=err or None, error_kw=dict(elinewidth=1, capsize=3, ecolor=INK))
            text = f"{v:.0%}" if key == "stalled" else f"{v:.2f}"
            ax.annotate(text, (v + err, y), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, 1 if key in ("quality", "stalled") else top * 1.3)
        ax.set_title(sub, loc="left", fontsize=10, color=INK)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for label, _ in layouts], fontsize=9, color=INK)
    fig.suptitle(f"E5: parallelism layouts at {n} callers (adaptive policy; one setting changed per run)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--deadline", type=float, default=1.0)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    e3(a.results, a.out_dir / "e3_router_filler.png", a.deadline)
    made = ["e3_router_filler.png"]
    if e3_stall_split(a.results, a.out_dir / "e3_stall_split.png"):
        made.append("e3_stall_split.png")
    e5(a.results, a.out_dir / "e5_layouts.png")
    e6(a.results, a.out_dir / "e6_scaling.png", a.deadline)
    made += ["e5_layouts.png", "e6_scaling.png"]
    print(f"wrote {', '.join(made)} to {a.out_dir}")


if __name__ == "__main__":
    main()
