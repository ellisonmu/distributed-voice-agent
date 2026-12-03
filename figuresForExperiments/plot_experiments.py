#!/usr/bin/env python3
"""Plot the voice-agent experiment results (E1-E6) from the Perlmutter summary CSVs.

Usage:
    python plot_experiments.py --results results --out-dir figures
    python plot_experiments.py --results results --out-dir figures --min-callers 8 --fmt pdf

Inputs (in --results): the e*_<jobid>.csv summaries and, optionally, stalls.csv.
Files are matched by prefix (e2_, e3_, ...), so job IDs can change. If an e1_*.csv
exists it gets the same baseline-vs-reference treatment; otherwise E1 is skipped.

Figures written:
    e1_*.png            (only if an e1_*.csv is present)
    e2_rag.png          retrieval on vs off
    e3_router.png       router variants (+ routing mix)
    e4_policies.png     routing policies (log latency axis)
    e4_stalls.png       stall rate by policy, split post-filler vs mid-answer
    e5_model_scale.png  70B / 405B / one small replica vs reference (latency, stalls, quality)
    e5_stall_split.png  where the stalls occur for each E5 variant
    e6_layout.png       8-GPU vs 16-GPU
    overview.png        every run at one caller count, side by side
    summary_table.csv   the numbers behind overview.png

 
 
    
    
Run Command : 
    cd distributed-voice-agent/figuresForExperiments
    python plot_experiments.py --results ../results --out-dir output    
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- config
# The run every E2/E3/E5/E6 variant is compared against. ASSUMPTION: the default
# adaptive config (16 GPUs, FSDP router trained on decision token, bank filler,
# retrieval on). Change the prefix if a different run is your baseline.
REFERENCE_PREFIX = "e3_router_decision_loss"
E4_FILLER = "generated"  # set by --filler

# prefix -> (display label, colour)
RUNS = {
    "e3_router_decision_loss": ("Reference (decision-loss router)", "#1f77b4"),
    "e3_router_base": ("E3: base 8B router", "#ff7f0e"),
    "e2_rag_off": ("E2: retrieval off", "#2ca02c"),
    "e5_70b_tp2": ("E5: 70B TP=2", "#d62728"),
    "e5_405b_tp2pp4": ("E5: 405B TP=2 x PP=4", "#9467bd"),
    "e5_one_small_replica": ("E5: 1 small replica", "#8c564b"),
    "e6_8gpu": ("E6: 8 GPUs", "#e377c2"),
}
POLICY_STYLE = {  # E4
    "adaptive": ("Adaptive (generated filler)", "#1f77b4"),
    "adaptive_no_filler": ("Adaptive, no filler", "#17becf"),
    "always_small": ("Always small", "#2ca02c"),
    "always_large": ("Always large", "#d62728"),
    "always_turbo": ("Always turbo", "#9467bd"),
}
BACKENDS = [("llm_small", "small", "#2ca02c"), ("llm_large", "large", "#d62728"),
            ("llm_turbo", "turbo", "#9467bd")]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "legend.fontsize": 8,
})


# --------------------------------------------------------------------------- loading
def job_id(path):
    m = re.search(r"_(\d+)\.csv$", path)
    return m.group(1) if m else None


def find(results, prefix):
    hits = sorted(glob.glob(os.path.join(results, f"{prefix}_*.csv")))
    return hits[0] if hits else None


def load(results, prefix, min_callers):
    p = find(results, prefix)
    if p is None:
        print(f"  [skip] no file for '{prefix}*'")
        return None
    df = pd.read_csv(p)
    df["job"] = job_id(p)
    df["runs_name"] = prefix
    df = df[df["n"] >= min_callers].sort_values(["policy", "n"]).reset_index(drop=True)
    return df


def load_stalls(results):
    p = os.path.join(results, "stalls.csv")
    if not os.path.exists(p):
        print("  [note] stalls.csv not found; stall-split figures skipped")
        return None
    s = pd.read_csv(p)
    s["job"] = s["run"].str.extract(r"run-(\d+)")[0]
    return s


def label(prefix):
    return RUNS[prefix][0]


def color(prefix):
    return RUNS[prefix][1]


def save(fig, out_dir, name, fmt):
    path = os.path.join(out_dir, f"{name}.{fmt}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- helpers
def metric_lines(ax, series, metric, ylabel, title, log=False, pct=False):
    """series: list of (label, colour, df, linestyle). One line per series vs n."""
    for lab, col, df, ls in series:
        y = df[metric] * (100 if pct else 1)
        ax.plot(df["n"], y, marker="o", ms=4, color=col, ls=ls, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({n for _, _, d, _ in series for n in d["n"]}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("concurrent callers")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")


def standard_panels(series, suptitle, extra_note=None):
    """2x3 grid used by E2 / E5 / E6: latency, stalls, quality, throughput."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    metric_lines(axes[0, 0], series, "ttfa_p50", "seconds", "Time to first audio, p50")
    metric_lines(axes[0, 1], series, "ttfa_p95", "seconds", "Time to first audio, p95")
    metric_lines(axes[0, 2], series, "ttsa_p95", "seconds", "Time to first answer audio, p95")
    metric_lines(axes[1, 0], series, "stalled", "% of turns", "Turns with a stall", pct=True)
    metric_lines(axes[1, 1], series, "quality", "judge score (0-1)", "Answer quality (405B judge)")
    metric_lines(axes[1, 2], series, "escalated", "% of turns", "Escalated to larger model", pct=True)
    axes[0, 1].axhline(1.0, color="grey", ls=":", lw=1)
    axes[0, 1].text(0.02, 1.01, "1.0 s target", transform=axes[0, 1].get_yaxis_transform(),
                    fontsize=7, color="grey")
    axes[1, 1].set_ylim(0, 1)
    axes[0, 0].legend(loc="best")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    if extra_note:
        fig.text(0.5, -0.01, extra_note, ha="center", fontsize=8, style="italic")
    return fig


# --------------------------------------------------------------------------- E1
def plot_e1(results, out_dir, fmt, min_callers, ref):
    p = find(results, "e1")
    if p is None:
        print("  [skip] E1: no e1_*.csv in results dir (README lists no E1 file)")
        return
    df = pd.read_csv(p)
    df = df[df["n"] >= min_callers]
    series = []
    for pol, g in df.groupby("policy"):
        series.append((pol, None, g.sort_values("n"), "-"))
    cmap = plt.get_cmap("tab10")
    series = [(l, cmap(i), d, ls) for i, (l, _, d, ls) in enumerate(series)]
    if ref is not None:
        series.append((label(REFERENCE_PREFIX), "k", ref, "--"))
    fig = standard_panels(series, "E1")
    save(fig, out_dir, "e1_overview", fmt)


# --------------------------------------------------------------------------- E2
def plot_e2(d, out_dir, fmt):
    ref, off = d.get(REFERENCE_PREFIX), d.get("e2_rag_off")
    if ref is None or off is None:
        print("  [skip] E2: need reference and e2_rag_off")
        return
    series = [(label(REFERENCE_PREFIX), color(REFERENCE_PREFIX), ref, "-"),
              (label("e2_rag_off"), color("e2_rag_off"), off, "-")]
    fig = standard_panels(series, "E2: retrieval on vs off (adaptive routing)")
    save(fig, out_dir, "e2_rag", fmt)


# --------------------------------------------------------------------------- E3
def routing_mix(ax, frames, title):
    """Stacked bars: share of turns served by small/large/turbo, per run and caller count."""
    labels, bottoms = [], None
    rows = []
    for lab, df in frames:
        for _, r in df.iterrows():
            rows.append((f"{lab}\nn={int(r['n'])}", r))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for col, name, c in BACKENDS:
        vals = np.array([r[col] for _, r in rows]) * 100
        ax.bar(x, vals, bottom=bottom, color=c, label=name, width=0.7)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in rows], fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("% of turns")
    ax.set_title(title)
    ax.legend(title="backend", loc="upper right")


def plot_e3(d, out_dir, fmt):
    keys = [REFERENCE_PREFIX, "e3_router_base"]
    frames = [(k, d[k]) for k in keys if d.get(k) is not None]
    if len(frames) < 2:
        print("  [skip] E3: need both router runs")
        return
    series = [(label(k), color(k), df, "-") for k, df in frames]
    fig = standard_panels(series, "E3: router variants (adaptive routing)")
    save(fig, out_dir, "e3_router", fmt)

    # routing mix as its own figure (it's the clearest explanation of the latency gap)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    routing_mix(ax, [(label(k).replace("Reference ", "Ref. "), df) for k, df in frames],
                "E3: which backend answered")
    save(fig, out_dir, "e3_routing_mix", fmt)


# --------------------------------------------------------------------------- E4
def plot_e4(d, s, out_dir, fmt):
    df = d.get("e4_policies")
    if df is None:
        print("  [skip] E4")
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    pols = [p for p in POLICY_STYLE if p in set(df["policy"])]
    series = [(POLICY_STYLE[p][0], POLICY_STYLE[p][1], df[df.policy == p], "-") for p in pols]
    metric_lines(axes[0, 0], series, "ttfa_p50", "seconds", "Time to first audio, p50", log=True)
    metric_lines(axes[0, 1], series, "ttfa_p95", "seconds", "Time to first audio, p95", log=True)
    metric_lines(axes[0, 2], series, "ttsa_p95", "seconds", "Time to first answer audio, p95", log=True)
    metric_lines(axes[1, 0], series, "turns_per_min", "turns / min", "Throughput")
    metric_lines(axes[1, 1], series, "quality", "judge score (0-1)", "Answer quality (405B judge)")
    metric_lines(axes[1, 2], series, "ttfa_le_1.0", "% of turns", "Turns with first audio <= 1.0 s",
                 pct=True)
    axes[1, 1].set_ylim(0, 1)
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"E4: routing policies (16 GPUs, {E4_FILLER} filler)", fontsize=12, fontweight="bold")
    if E4_FILLER == "generated":
        fig.text(0.5, -0.01, "Adaptive here uses generated filler, so its answer start includes the "
                 "filler line; other experiments use the bank filler and are not directly comparable.",
                 ha="center", fontsize=8, style="italic")
    save(fig, out_dir, "e4_policies", fmt)

    if s is None:
        return
    sj = s[s["job"] == df["job"].iloc[0]]
    sj = sj[sj["n"] >= df["n"].min()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (col, ttl) in zip(axes, [("stalled", "All stalled turns"),
                                     ("mid_answer_stalled", "Stalls inside the answer")]):
        for p in pols:
            g = sj[sj.policy == p].sort_values("n")
            if len(g):
                ax.plot(g["n"], g[col] * 100, marker="o", ms=4, color=POLICY_STYLE[p][1],
                        label=POLICY_STYLE[p][0])
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sj["n"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("concurrent callers")
        ax.set_title(ttl)
    axes[0].set_ylabel("% of turns")
    axes[0].legend()
    fig.suptitle("E4: stall rate by policy", fontsize=12, fontweight="bold")
    save(fig, out_dir, "e4_stalls", fmt)


# --------------------------------------------------------------------------- E5
def plot_e5(d, s, out_dir, fmt):
    keys = [REFERENCE_PREFIX, "e5_70b_tp2", "e5_405b_tp2pp4", "e5_one_small_replica"]
    frames = [(k, d[k]) for k in keys if d.get(k) is not None]
    if len(frames) < 2:
        print("  [skip] E5")
        return
    # E5 variants only ran at n=1 and n=32, so lines are poor; compare at n=32 with bars.
    n = 32
    rows = []
    for k, df in frames:
        r = df[df["n"] == n]
        if len(r):
            rows.append((k, r.iloc[0]))
    panels = [
        (["ttfa_p50", "ttfa_p95"], "Time to first audio (s)"),
        (["ttsa_p50", "ttsa_p95"], "Time to first answer audio (s)"),
        (["stalled"], "Stalled turns (%)"),
        (["quality"], "Answer quality (0-1)"),
        (["escalated"], "Escalated (%)"),
        (["turns_per_min"], "Throughput (turns/min)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (cols, ttl) in zip(axes.flat, panels):
        x = np.arange(len(rows))
        w = 0.8 / len(cols)
        for j, c in enumerate(cols):
            scale = 100 if c in ("stalled", "escalated") else 1
            vals = [r[c] * scale for _, r in rows]
            bars = ax.bar(x + j * w - 0.4 + w / 2, vals, w,
                          color=[color(k) for k, _ in rows],
                          alpha=1.0 if j == len(cols) - 1 else 0.55,
                          label=c.split("_")[-1] if len(cols) > 1 else None)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v < 10 else f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([label(k).replace(": ", ":\n").replace(" (", "\n(") for k, _ in rows],
                           fontsize=6.5)
        ax.set_title(ttl)
        ax.grid(axis="x", visible=False)
        if len(cols) > 1:
            ax.legend(title="percentile", loc="upper left")
    axes[1, 0].set_ylim(0, 1)
    fig.suptitle(f"E5: larger models and fewer replicas, {n} callers", fontsize=12, fontweight="bold")
    fig.text(0.5, -0.01, "Light bars = p50, dark bars = p95. E5 variants only ran at 1 and 32 callers.",
             ha="center", fontsize=8, style="italic")
    save(fig, out_dir, "e5_model_scale", fmt)

    if s is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(rows))
    post, mid = [], []
    for k, r in rows:
        g = s[(s["job"] == r["job"]) & (s["n"] == n)]
        post.append(g["post_filler_stalled"].iloc[0] * 100 if len(g) else np.nan)
        mid.append(g["mid_answer_stalled"].iloc[0] * 100 if len(g) else np.nan)
    ax.bar(x - 0.2, post, 0.4, label="silence after filler line", color="#4c72b0")
    ax.bar(x + 0.2, mid, 0.4, label="gap inside answer", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels([label(k).replace(": ", ":\n") for k, _ in rows], fontsize=7)
    ax.set_ylabel("% of turns")
    ax.set_title(f"E5: where stalls occur ({n} callers)")
    ax.legend()
    save(fig, out_dir, "e5_stall_split", fmt)


# --------------------------------------------------------------------------- E6
def plot_e6(d, out_dir, fmt):
    ref, e6 = d.get(REFERENCE_PREFIX), d.get("e6_8gpu")
    if e6 is None:
        print("  [skip] E6")
        return
    series = [(label("e6_8gpu"), color("e6_8gpu"), e6, "-")]
    if ref is not None:
        series.insert(0, (label(REFERENCE_PREFIX) + " (16 GPUs)", color(REFERENCE_PREFIX), ref, "-"))
    fig = standard_panels(series, "E6: 8-GPU layout (no 405B) vs 16-GPU reference")
    save(fig, out_dir, "e6_layout", fmt)


# --------------------------------------------------------------------------- overview
def plot_overview(d, e4, out_dir, fmt, n=32):
    rows = []
    for k in RUNS:
        df = d.get(k)
        if df is None:
            continue
        r = df[df["n"] == n]
        if len(r):
            x = r.iloc[0].to_dict()
            x["run"] = label(k)
            x["key"] = k
            rows.append(x)
    if not rows:
        return
    t = pd.DataFrame(rows)
    cols = ["run", "n", "turns", "turns_per_min", "ttfa_p50", "ttfa_p95", "ttsa_p50", "ttsa_p95",
            "ttfa_le_1.0", "stalled", "stall_s_p95", "escalated", "quality", "wer", "unsafe",
            "filler_claims"]
    t[cols].round(3).to_csv(os.path.join(out_dir, "summary_table.csv"), index=False)
    print(f"  wrote {os.path.join(out_dir, 'summary_table.csv')}")

    panels = [("ttfa_p95", "TTFA p95 (s)", 1), ("ttsa_p95", "Full answer p95 (s)", 1),
              ("stalled", "Stalled turns (%)", 100), ("escalated", "Escalated (%)", 100),
              ("quality", "Quality (0-1)", 1), ("ttfa_le_1.0", "First audio <= 1.0 s (%)", 100)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (c, ttl, sc) in zip(axes.flat, panels):
        vals = t[c] * sc
        bars = ax.barh(t["run"], vals, color=[color(k) for k in t["key"]])
        for b, v in zip(bars, vals):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.2f}" if v < 10 else f" {v:.0f}",
                    va="center", fontsize=7)
        ax.invert_yaxis()
        ax.set_title(ttl)
        ax.grid(axis="y", visible=False)
        if c != "ttfa_p95" and ax not in axes[:, 0]:
            ax.set_yticklabels([])
    axes[1, 0].set_xlim(0, 100)
    axes[1, 1].set_xlim(0, 1)
    axes[1, 2].set_xlim(0, 100)
    fig.suptitle(f"All adaptive runs at {n} concurrent callers", fontsize=12, fontweight="bold")
    save(fig, out_dir, "overview", fmt)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="results", help="directory with the summary CSVs")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--fmt", default="png", choices=["png", "pdf", "svg"])
    ap.add_argument("--min-callers", type=int, default=8,
                    help="drop caller counts below this (n=1 runs only have 2 turns). default 8")
    ap.add_argument("--filler", default="generated", choices=["generated", "bank"],
                    help="filler used by the E4 run: generated (Llama 3.3 run) or bank (Llama 3.1 run)")
    args = ap.parse_args()
    global E4_FILLER
    E4_FILLER = args.filler
    POLICY_STYLE["adaptive"] = (f"Adaptive ({E4_FILLER} filler)", POLICY_STYLE["adaptive"][1])

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading from {args.results}")
    prefixes = list(RUNS) + ["e4_policies"]
    d = {k: load(args.results, k, args.min_callers) for k in prefixes}
    s = load_stalls(args.results)
    if d.get(REFERENCE_PREFIX) is None:
        print(f"  [warn] reference run '{REFERENCE_PREFIX}' missing; comparisons will be partial")

    print("Plotting")
    plot_e1(args.results, args.out_dir, args.fmt, args.min_callers, d.get(REFERENCE_PREFIX))
    plot_e2(d, args.out_dir, args.fmt)
    plot_e3(d, args.out_dir, args.fmt)
    plot_e4(d, s, args.out_dir, args.fmt)
    plot_e5(d, s, args.out_dir, args.fmt)
    plot_e6(d, args.out_dir, args.fmt)
    plot_overview(d, None, args.out_dir, args.fmt)
    print("Done")


if __name__ == "__main__":
    main()
