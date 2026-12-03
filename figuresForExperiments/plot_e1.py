"""E1 calibration graphs. Data transcribed from e1-calibration.md."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"always_small": "#2a9d8f", "always_large": "#e9a03b", "always_turbo": "#c8473d"}
LAB = {"always_small": "8B (small)", "always_large": "70B (large)", "always_turbo": "405B (turbo)"}
N = [1, 8, 32]

# policy: (p50, p95, pct<=1s, pct stalled, turns)
RUNS = {
    "always_small": dict(p50=[0.87, 0.80, 0.78], p95=[1.15, 1.26, 1.14], ok=[83, 81, 84], stall=[0, 0, 0], turns=[6, 47, 192]),
    "always_large": dict(p50=[0.92, 1.12, 1.08], p95=[1.44, 1.73, 1.91], ok=[75, 41, 41], stall=[0, 0, 0], turns=[4, 32, 131]),
    "always_turbo": dict(p50=[2.17, 2.54, 5.75], p95=[3.02, 3.91, 17.84], ok=[0, 0, 0], stall=[0, 0, 25], turns=[4, 38, 118]),
}
SNR = ["clean", "20 dB", "10 dB", "5 dB", "0 dB"]
WER_S = [8.0, 11.1, 10.2, 10.6, 13.7]; W_S = [377, 287, 384, 415, 336]
WER_L = [5.6, 6.9, 5.3, 7.1, 9.3];     W_L = [391, 378, 673, 495, 504]
# stage: (base, per_inflight, fitted_up_to, samples)
STAGES = {
    "ASR small": (0.101, 0.024, 1, 244), "ASR large": (0.221, 0.073, 1, 206),
    "8B first sentence": (0.315, 0.024, 4, 245), "70B first sentence": (0.580, 0.023, 4, 157),
    "405B first sentence": (1.623, 0.425, 2, 41), "TTS": (0.167, 0.055, 4, 1532),
}
SCOL = dict(zip(STAGES, ["#7fb7be", "#2e6f7e", "#2a9d8f", "#e9a03b", "#c8473d", "#7a6c9d"]))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})

def ttfa(ax):
    for p, r in RUNS.items():
        ax.plot(N, r["p95"], "o-", color=COL[p], label=f"{LAB[p]} p95")
        ax.plot(N, r["p50"], "o--", color=COL[p], alpha=.55, mfc="white", label=f"{LAB[p]} p50")
    ax.axhline(1.0, color="k", lw=1, ls=":"); ax.text(1.05, 1.07, "1 s deadline", fontsize=8)
    ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.set_xticks(N); ax.set_xticklabels(N)
    ax.set_xlabel("Concurrent callers (N)"); ax.set_ylabel("TTFA (s, log scale)")
    ax.set_title("Time to first audio vs. load"); ax.legend(fontsize=7, ncol=2)
    ax.annotate("405B saturates:\n17.8 s p95, 25 % stalled", (32, 17.84), (3, 9), fontsize=8,
                arrowprops=dict(arrowstyle="->"))

def hit(ax):
    w = .26; x = np.arange(3)
    for i, (p, r) in enumerate(RUNS.items()):
        b = ax.bar(x + (i - 1) * w, r["ok"], w, color=COL[p], label=LAB[p])
        for xi, v, t in zip(x + (i - 1) * w, r["ok"], r["turns"]):
            ax.text(xi, v + 1.5, f"{v}%", ha="center", fontsize=7)
        for xi, s in zip(x + (i - 1) * w, r["stall"]):
            if s: ax.text(xi, 8, f"{s}%\nstalled", ha="center", fontsize=7, color="white", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"N = {n}\n(turns: {RUNS['always_small']['turns'][i]}/"
        f"{RUNS['always_large']['turns'][i]}/{RUNS['always_turbo']['turns'][i]})" for i, n in enumerate(N)], fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("Turns with TTFA ≤ 1 s (%)")
    ax.set_title("Deadline hit rate"); ax.legend(fontsize=8)

def wer(ax):
    x = np.arange(len(SNR)); w = .36
    b1 = ax.bar(x - w/2, WER_S, w, color="#7fb7be", label="Whisper small")
    b2 = ax.bar(x + w/2, WER_L, w, color="#2e6f7e", label="Whisper large-v3")
    for xi, v, n in zip(x - w/2, WER_S, W_S): ax.text(xi, v + .25, f"{v}\n(n={n})", ha="center", fontsize=6.5)
    for xi, v, n in zip(x + w/2, WER_L, W_L): ax.text(xi, v + .25, f"{v}\n(n={n})", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(SNR); ax.set_ylim(0, 17)
    ax.set_xlabel("Injected noise (clean → noisy)"); ax.set_ylabel("WER (%)")
    ax.set_title("ASR word error rate by noise level"); ax.legend(fontsize=8)

def model(ax):
    xs = np.linspace(0, 4, 50)
    for s, (b, m, upto, n) in STAGES.items():
        solid = xs <= upto
        ax.plot(xs[solid], b + m * xs[solid], color=SCOL[s], lw=2, label=f"{s} (n={n})")
        ax.plot(xs[xs >= upto], b + m * xs[xs >= upto], color=SCOL[s], lw=1.5, ls="--", alpha=.7)
        ax.plot([0], [b], "o", color=SCOL[s], ms=4)
    ax.axhline(4.0, color="k", ls=":", lw=1); ax.text(0.05, 4.07, "max_wait_s = 4.0 s", fontsize=8)
    ax.set_xlabel("Requests already in flight"); ax.set_ylabel("Stage latency (s)")
    ax.set_title("Fitted latency model\n(solid = fitted range, dashed = extrapolated)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, .93))

PANELS = {"e1_ttfa": ttfa, "e1_deadline_hit": hit, "e1_wer_by_noise": wer, "e1_latency_model": model}

if __name__ == "__main__":
    out = "/mnt/user-data/outputs/"
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, f in zip(axs.flat, PANELS.values()): f(ax)
    fig.suptitle("E1 Calibration: 16-GPU layout, base 8B router (job 62051673)", fontsize=13, y=.995)
    fig.text(.5, .003, "N = 1 rows have only 4–6 turns each and are noisy. 405B model rests on 41 samples at 0–2 in flight.",
             ha="center", fontsize=8, style="italic")
    fig.tight_layout(rect=(0, .02, 1, .98)); fig.savefig(out + "e1_overview.png"); plt.close(fig)
    for name, f in PANELS.items():
        fig, ax = plt.subplots(figsize=(7, 4.8)); f(ax); fig.tight_layout()
        fig.savefig(out + name + ".png"); plt.close(fig)
