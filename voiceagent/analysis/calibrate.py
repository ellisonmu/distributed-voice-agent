"""Fits the scheduler's latency model from logged runs (E1): for each stage, a line
latency = base_s + per_inflight_s * inflight, fitted to the median latency at each in-flight
count with enough samples. Write the output JSON and point the config's `latency:` at it."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from voiceagent.analysis.common import load_run, measured_turns
from voiceagent.config import LATENCY_KEYS, TURBO_LATENCY_KEY


MIN_SAMPLES_PER_LEVEL = 5
# A run where more than this share of turns stalled mid-reply was overloaded: queues grew for
# the whole run, so latency there is not a function of the in-flight count. Leave it out.
MAX_STALLED_SHARE = 0.05


def _fit_stage(samples: list[tuple[int, float]], min_per_level: int) -> dict[str, float]:
    """Fits the line to the median latency at each in-flight count that has at least
    `min_per_level` samples. Overloaded runs leave a sparse, scattered tail at high in-flight
    counts (the 405B at 32 callers: 2-4 samples per count, 3-13 s); a fit over raw samples is
    dragged by that tail and overstates the latency at low load."""
    by_level: dict[int, list[float]] = defaultdict(list)
    for inflight, duration in samples:
        by_level[inflight].append(duration)
    levels = sorted(i for i, d in by_level.items() if len(d) >= min_per_level) or sorted(by_level)
    used = [d for i in levels for d in by_level[i]]
    x = np.array(levels, dtype=float)
    y = np.array([np.median(by_level[i]) for i in levels])
    base, slope = float(np.median(used)), 0.0
    if len(levels) > 1:
        s, b = (float(v) for v in np.polyfit(x, y, 1))
        if s >= 0:
            base, slope = b, s
    return {"base_s": base, "per_inflight_s": slope, "samples": len(samples), "samples_used": len(used),
            "max_inflight_fitted": int(max(levels))}


def fit(paths: list[str], min_per_level: int = MIN_SAMPLES_PER_LEVEL,
        max_stalled: float = MAX_STALLED_SHARE) -> dict[str, dict[str, float]]:
    samples: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for path in paths:
        meta, records = load_run(path)
        turns = [r for r in measured_turns(meta, records) if not r.get("error")]
        stalled = sum(r.get("stall_count", 0) > 0 for r in turns) / len(turns) if turns else 0.0
        if stalled > max_stalled:
            print(f"skipping {path}: {stalled:.0%} of turns stalled (overloaded)")
            continue
        for r in turns:
            for s in r["stages"]:
                samples[s["key"]].append((s["inflight"], s["t1"] - s["t0"]))
    return {key: _fit_stage(samples[key], min_per_level)
            for key in (*LATENCY_KEYS, TURBO_LATENCY_KEY) if samples[key]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--min-samples-per-level", type=int, default=MIN_SAMPLES_PER_LEVEL,
                   help="in-flight counts with fewer samples are left out of the fit")
    a = p.parse_args()
    params = fit([x for x in a.runs if not x.endswith(".meta.json")], a.min_samples_per_level)
    missing = set(LATENCY_KEYS) - set(params)
    if missing:
        raise SystemExit(f"no samples for {sorted(missing)}: include always_small and always_large runs "
                         "(and always_turbo on the 16-GPU layout)")
    Path(a.out).write_text(json.dumps(params, indent=2))
    for key, v in params.items():
        print(f"{key:28s} base={v['base_s']:.3f}s  per_inflight={v['per_inflight_s']:.4f}s  "
              f"n={v['samples_used']}/{v['samples']}  fitted up to {v['max_inflight_fitted']} in flight")


if __name__ == "__main__":
    main()
