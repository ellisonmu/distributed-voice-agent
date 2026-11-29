"""Splits the stall metric into the silence right after the holding line and stalls inside the answer.

A turn is "stalled" if any silence between its clips is longer than player.STALL_THRESHOLD_S. With
the short bank filler, most of those silences are the wait between the end of the holding line and
the first answer sentence, not a pause in the middle of the answer. The records keep only the
total, so this reconstructs the first gap: a bank line always plays for the same length, and that
length is the smallest filler-start-to-answer-start time seen for the line (every turn whose answer
was ready before the line ended starts the answer exactly then). The rest of the stall time is
mid-answer. Generated filler lines are unique, so their length can't be recovered and those turns
are left out of the post-filler columns.

    python -m voiceagent.analysis.stalls logs/run-*/adaptive_n*.jsonl --out stalls.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np

from voiceagent.analysis.common import load_run, measured_turns
from voiceagent.player import STALL_THRESHOLD_S


def filler_lengths(records: list[dict]) -> dict[str, float]:
    """Line -> playback length, for lines whose shortest lead time occurs at least twice."""
    leads: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get("filler_text") and r.get("t_first_answer_audio") is not None and r.get("t_first_audio") is not None:
            leads[r["filler_text"]].append(round(r["t_first_answer_audio"] - r["t_first_audio"], 6))
    out = {}
    for line, v in leads.items():
        m = min(v)
        if Counter(v)[m] >= 2:
            out[line] = m
    return out


def split_turn(r: dict, lengths: dict[str, float]) -> tuple[float | None, int, float]:
    """(post-filler gap or None if unknown/no filler, mid-answer stall count, mid-answer stall seconds)."""
    post = None
    if r.get("filler_text") and r["filler_text"] in lengths and r.get("t_first_answer_audio") is not None:
        post = max(0.0, r["t_first_answer_audio"] - r["t_first_audio"] - lengths[r["filler_text"]])
    elif r.get("filler_text"):
        return None, 0, 0.0  # can't separate the two
    post_stall = post is not None and post > STALL_THRESHOLD_S
    mid_count = r["stall_count"] - int(post_stall)
    mid_s = r["stall_total_s"] - (post if post_stall else 0.0)
    return post, mid_count, max(0.0, mid_s)


def _pct(v: list[float], q: float) -> float | None:
    return float(np.percentile(v, q)) if v else None


def summarize(meta: dict, records: list[dict], lengths: dict[str, float]) -> dict:
    ok = [r for r in measured_turns(meta, records) if r["error"] is None]
    split = [(r, *split_turn(r, lengths)) for r in ok]
    known = [s for s in split if not (s[0].get("filler_text") and s[1] is None)]
    posts = [p for _, p, _, _ in known if p is not None]
    row = {"policy": meta["policy"], "n": meta["n_callers"], "turns": len(ok),
           "stalled": sum(r["stall_count"] > 0 for r in ok) / len(ok) if ok else None,
           "split_turns": len(known), "filler_turns": len(posts),
           "post_filler_stalled": sum(p > STALL_THRESHOLD_S for p in posts) / len(known) if known else None,
           "post_filler_gap_p50": _pct(posts, 50), "post_filler_gap_p95": _pct(posts, 95),
           "mid_answer_stalled": sum(c > 0 for _, _, c, _ in known) / len(known) if known else None,
           "mid_answer_stall_s_p95": _pct([s for _, _, c, s in known if c > 0], 95)}
    for tier in ("small", "large", "turbo"):
        t = [s for s in known if s[0]["llm_model"] == tier]
        row[f"mid_answer_stalled_{tier}"] = sum(c > 0 for _, _, c, _ in t) / len(t) if t else None
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    runs = [(x, *load_run(x)) for x in a.runs if not x.endswith(".meta.json")]
    # The bank lines and the TTS model are the same in every sweep, so pool all turns to find each
    # line's length (small sweeps alone may not have two gap-free turns for every line).
    lengths = filler_lengths([r for _, _, records in runs for r in records])
    rows = [{"run": path.rsplit("/", 1)[0], **summarize(meta, records, lengths)} for path, meta, records in runs]
    cols = list(rows[0])
    print(" ".join(f"{c[:18]:>18s}" for c in cols))
    for r in rows:
        print(" ".join(f"{(f'{v:.3f}' if isinstance(v, float) else str(v))[-18:]:>18s}" for v in r.values()))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
