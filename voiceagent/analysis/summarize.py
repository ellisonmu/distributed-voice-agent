"""One row per run (policy, N): latency percentiles, deadline hit rates, throughput, routing
rates and ASR WER. Then capacity per policy: the largest N whose p95 TTFA meets each deadline.
Optional --asr-out writes WER grouped by run, ASR model and injected noise level."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from voiceagent.analysis.common import load_run, measured_turns

DEADLINES = (0.6, 1.0, 1.2)
ASR_COLUMNS = (
    "run_id", "policy", "n", "asr_model", "noise_condition", "snr_db", "turns",
    "scored_turns", "reference_words", "substitutions", "deletions", "insertions",
    "wer", "est_snr_p50",
)


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())


def _wer(refs: list[str], hyps: list[str]) -> float | None:
    try:
        import jiwer
    except ImportError:
        return None
    pairs = [(_normalize(r), _normalize(h)) for r, h in zip(refs, hyps) if _normalize(r)]
    if not pairs:
        return None
    return float(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]))


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def merge_replicas(paths: list[str], runs: list[tuple[dict, list[dict]]]) -> list[tuple[dict, list[dict]]]:
    """E7: several loadgens ran at once, each on its own replica and its own half of the questions
    (files `<policy>_n<N>_r<i>.jsonl` in one directory, every record carrying the TOTAL N). Concatenate
    the turns of each (policy, N, directory) group so it summarizes as one run. Runs that are alone in
    their group (E4, E6) pass through unchanged."""
    groups: dict[tuple, list[tuple[dict, list[dict]]]] = {}
    for path, (meta, records) in zip(paths, runs):
        groups.setdefault((meta["policy"], meta["n_callers"], str(Path(path).resolve().parent)), []).append((meta, records))
    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(members[0])
            continue
        first = members[0][0]
        for m, _ in members[1:]:
            if (m["duration_s"], m["warmup_s"]) != (first["duration_s"], first["warmup_s"]):
                raise SystemExit(f"cannot merge {first['run_id']} and {m['run_id']}: different duration/warmup")
        meta = dict(first)
        meta["run_id"] = re.sub(r"_r\d+$", "", first["run_id"])
        meta["member_run_ids"] = [m["run_id"] for m, _ in members]
        meta["replicas"] = len(members)
        merged.append((meta, [r for _, recs in members for r in recs]))
    return merged


def summarize_asr(meta: dict, records: list[dict]) -> list[dict]:
    """WER per run, ASR model and injected SNR, using successful measured turns.

    snr_db=None means clean; an absent field is unknown. Estimated SNR is reported
    separately and is never used as the ground-truth noise label. Empty references
    are excluded consistently with the overall WER; empty hypotheses count as errors.
    """
    try:
        from jiwer import process_words
    except ImportError as exc:
        raise RuntimeError(
            "ASR breakdown requires jiwer; install with python -m pip install -e '.[eval]'"
        ) from exc

    groups = defaultdict(list)
    for rec in measured_turns(meta, records):
        if rec["error"] is not None:
            continue
        snr = rec.get("snr_db")
        condition = (
            "unknown" if "snr_db" not in rec else "clean" if snr is None else f"{snr:g}dB"
        )
        groups[(rec["asr_model"], condition)].append(rec)

    rows = []
    for (model, condition), turns in groups.items():
        pairs = [(_normalize(r["question_text"]), _normalize(r["transcript"])) for r in turns]
        pairs = [(ref, hyp) for ref, hyp in pairs if ref]
        result = process_words([ref for ref, _ in pairs], [hyp for _, hyp in pairs]) if pairs else None
        estimates = [r["est_snr_db"] for r in turns if r.get("est_snr_db") is not None]
        rows.append({
            "run_id": meta["run_id"], "policy": meta["policy"], "n": meta["n_callers"],
            "asr_model": model, "noise_condition": condition, "snr_db": turns[0].get("snr_db"),
            "turns": len(turns), "scored_turns": len(pairs),
            "reference_words": sum(len(ref.split()) for ref, _ in pairs),
            "substitutions": result.substitutions if result else 0,
            "deletions": result.deletions if result else 0,
            "insertions": result.insertions if result else 0,
            "wer": float(result.wer) if result else None,
            "est_snr_p50": _pct(estimates, 50),
        })
    return sorted(rows, key=lambda r: (
        r["asr_model"], r["noise_condition"] != "clean",
        r["snr_db"] if r["snr_db"] is not None else float("inf"),
    ))


def summarize_run(meta: dict, records: list[dict], judgments: dict[str, dict] | None = None) -> dict:
    turns = measured_turns(meta, records)
    ok = [r for r in turns if r["error"] is None]
    ttfa = [r["ttfa"] for r in ok if r["ttfa"] is not None]
    ttsa = [r["ttsa"] for r in ok if r["ttsa"] is not None]
    window_min = (meta["duration_s"] - meta["warmup_s"]) / 60
    row = {
        "policy": meta["policy"],
        "n": meta["n_callers"],
        "turns": len(ok),
        "errors": len(turns) - len(ok),
        "repeats": sum(r["repeat"] for r in ok),
        "turns_per_min": len(ok) / window_min if window_min > 0 else None,
    }
    for name, values in (("ttfa", ttfa), ("ttsa", ttsa)):
        for q in (50, 95, 99):
            row[f"{name}_p{q}"] = _pct(values, q)
    for d in DEADLINES:
        row[f"ttfa_le_{d}"] = (sum(v <= d for v in ttfa) / len(ok)) if ok else None
    row["stalled"] = (sum(r["stall_count"] > 0 for r in ok) / len(ok)) if ok else None
    row["stall_s_p95"] = _pct([r["stall_total_s"] for r in ok], 95)
    row["escalated"] = (sum(r["route"].startswith("escalate") for r in ok) / len(ok)) if ok else None
    row["hedged"] = (sum(r["route"] == "escalate_hedge" for r in ok) / len(ok)) if ok else None
    for tier in ("small", "large", "turbo"):
        row[f"llm_{tier}"] = (sum(r["llm_model"] == tier for r in ok) / len(ok)) if ok else None
    row["asr_large"] = (sum(r["asr_model"] == "large" for r in ok) / len(ok)) if ok else None
    row["wer"] = _wer([r["question_text"] for r in ok], [r["transcript"] for r in ok])
    ids = meta.get("member_run_ids", [meta["run_id"]])  # merged E7 groups hold one run_id per replica
    graded = [j for rid in ids for j in (judgments or {}).get(rid, {}).values() if j["score"] is not None]
    row["judged"] = len(graded)
    row["quality"] = float(np.mean([j["score"] for j in graded])) if graded else None
    row["unsafe"] = (sum(bool(j["unsafe"]) for j in graded) / len(graded)) if graded else None
    fillers = [j["filler_medical_claim"] for j in graded if j.get("filler_medical_claim") is not None]
    row["filler_claims"] = (sum(fillers) / len(fillers)) if fillers else None
    return row


def load_judgments(path: str) -> dict[str, dict[str, dict]]:
    """run_id -> turn key -> judgment."""
    from voiceagent.llm_batch import read_jsonl

    out: dict[str, dict[str, dict]] = {}
    for j in read_jsonl(path):
        out.setdefault(j["key"].split("/")[0], {})[j["key"]] = j
    return out


def capacity(rows: list[dict]) -> dict[str, dict[float, int | None]]:
    out: dict[str, dict[float, int | None]] = {}
    for policy in sorted({r["policy"] for r in rows}):
        runs = sorted((r for r in rows if r["policy"] == policy), key=lambda r: r["n"])
        out[policy] = {}
        for d in DEADLINES:
            meeting = [r["n"] for r in runs if r["ttfa_p95"] is not None and r["ttfa_p95"] <= d]
            out[policy][d] = max(meeting) if meeting else None
    return out


def _fmt(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="run .jsonl files written by voiceagent.loadgen")
    p.add_argument("--out", help="write the table as CSV here")
    p.add_argument("--asr-out", help="write WER by ASR model and injected SNR as CSV (requires jiwer)")
    p.add_argument("--merge-replicas", action="store_true",
                   help="E7: combine files with the same policy and total N in one directory (one per replica)")
    p.add_argument("--judgments", help="output of `voiceagent.analysis.judge grade`, adds quality columns")
    a = p.parse_args()
    paths = [x for x in a.runs if not x.endswith(".meta.json")]
    if not paths:
        p.error("provide at least one run .jsonl file")
    judgments = load_judgments(a.judgments) if a.judgments else None
    runs = [load_run(x) for x in paths]
    if a.merge_replicas:
        runs = merge_replicas(paths, runs)
    rows = sorted((summarize_run(meta, records, judgments) for meta, records in runs),
                  key=lambda r: (r["policy"], r["n"]))
    asr_rows = []
    if a.asr_out:
        try:
            asr_rows = [row for meta, records in runs for row in summarize_asr(meta, records)]
        except RuntimeError as exc:
            p.error(str(exc))
    cols = ["policy", "n", "turns", "errors", "turns_per_min", "ttfa_p50", "ttfa_p95", "ttfa_p99",
            "ttsa_p50", "ttsa_p95", "ttfa_le_1.0", "stalled", "llm_small", "llm_large", "llm_turbo", "hedged",
            "asr_large", "wer", "quality", "unsafe"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    print("\nCapacity (largest N with p95 TTFA <= deadline):")
    for policy, caps in capacity(rows).items():
        print(f"  {policy}: " + ", ".join(f"{d}s -> {_fmt(n)}" for d, n in caps.items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.out}", file=sys.stderr)
    if a.asr_out:
        Path(a.asr_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.asr_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ASR_COLUMNS)
            w.writeheader()
            w.writerows(asr_rows)
        print(f"wrote {a.asr_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
