# E3: Router and filler

**Owner:** Ellison Murray. **Status:** done 2026-11-28 (jobs `62192063`, `62192064`); graded by the
405B judge 2026-11-29 (job `62204366`).

**Done when:** the adaptive policy is compared with the fine-tuned and the base router, and the
effect of the filler is measured.

## Runs

Adaptive policy on the 16-GPU layout, `N` = 8, 32, 64, 120 s each. Both runs use the 12 fixed
filler lines (`voiceagent/filler.py`, at most 6 words). E4's adaptive rows are the earlier
version: the first FSDP adapter and generated filler. Routing accuracy is from Task 4 on the
198-question `val.jsonl`.

| Router | Routing accuracy | Job |
|---|---|---|
| Base 8B, prompt only | 46.5 % | `62192064` |
| FSDP adapter, loss on the whole target (E4) | 59.6 % | `62103919` |
| FSDP adapter, loss on the decision token only | 74.7 % | `62192063` |

## Results at 64 callers

| | E4 (old router, generated filler) | Decision-loss router | Base router |
|---|---|---|---|
| Turns | 156 | 179 | 214 |
| TTFA p50 / p95 | 0.74 / 1.14 s | 0.42 / 1.15 s | 0.76 / 1.26 s |
| TTFA ≤ 1 s | 87 % | 91 % | 78 % |
| TTSA p50 / p95 | 6.27 / 8.09 s | 1.93 / 4.85 s | 0.98 / 2.44 s |
| Answered by 8B / 70B / 405B | 17 / 57 / 26 % | 43 / 34 / 23 % | 75 / 25 / 0 % |
| Stalled | 2 % | 20 % | 0 % |
| Quality | 0.65 | 0.65 | 0.62 |

Quality by N (8, 32, 64): decision-loss router 0.76, 0.67, 0.65; base router 0.72, 0.64, 0.62.
Standard error is about 0.03 per row at 64 callers and about 0.09 at 8.

Figures: `figures/e3_router_filler.png` (latency and quality by N for the three versions) and
`figures/e3_stall_split.png` (stall split), from `python -m voiceagent.analysis.compare --out-dir figures`.

## Findings

- **Short fixed filler cut the time to the answer by about 4.3 s.** TTSA p50 fell from 6.27 s to
  1.93 s at 64 callers, while TTFA p95 stayed at 1.15 s. The answer no longer waits behind a
  14-word generated line.
- **The decision-loss router answers more questions with the 8B without losing quality.** It kept
  43 % of turns on the 8B (E4: 17 %), and quality is the same as E4 (0.65). It never outputs
  ESCALATE (as in Task 4): 152 turns were routed EXPERT and 117 ANSWER at 64 callers. The
  scheduler sends EXPERT turns to the 70B when the 405B is busy, which is where the 70B share
  comes from.
- **The base router is faster and slightly worse.** It never outputs EXPERT, so the 405B is never
  used; 75 % of turns stay on the 8B. TTSA p50 is 0.98 s, but TTFA ≤ 1 s drops to 78 %, because
  the 8B answer itself is the first audio and there is no filler to cover it. Quality is 0.62–0.64
  against 0.65–0.67 for the fine-tuned router at 32 and 64 callers. The gap is about one standard
  error per row, so it is suggestive, not conclusive.
- **The stalls are the silence after the filler, not gaps in the answer.** With 6-word filler, the
  line (1.6–2.3 s of audio) often ends before the 405B's first sentence is ready.
  `voiceagent/analysis/stalls.py` separates the two (below). Almost every stalled turn is the
  post-filler wait; gaps inside the answer occur in 2 % of turns, all on the 405B.

## Stall split

A bank line always plays for the same length, so the length is recovered from the runs (the
shortest filler-to-answer time for each line, which repeats exactly in 37–79 turns per line). The
post-filler gap is the rest of the wait; any remaining stall time is mid-answer.

| Run | N | Stalled | After filler | Gap after filler p95 | Mid-answer | Mid-answer, 405B turns |
|---|---|---|---|---|---|---|
| Decision-loss router | 8 | 57 % | 57 % | 2.78 s | 0 % | 0 % |
| Decision-loss router | 32 | 30 % | 29 % | 2.82 s | 2 % | 7 % |
| Decision-loss router | 64 | 20 % | 20 % | 3.02 s | 2 % | 7 % |
| Base router | 8–64 | 0 % | 0 % | 0 s | 0 % | — |

At 8 callers more turns go to the 405B (71 %), so more of them wait after the filler. The
post-filler gap could be closed by playing a second filler line when the first ends and the answer
is not ready; this has not been tried.

## Limitations

- The decision-loss variant was chosen after seeing its accuracy on the same `val.jsonl`, so 74.7 %
  is optimistic.
- One run per router, 120 s per N.
- E4 and the decision-loss run differ in both router and filler; the TTSA drop is attributed to
  the filler because TTSA depends on the filler's length and the router mix moved turns toward the
  8B, which has no filler at all.

## Reproduce

```bash
ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router SWEEP_POLICIES=adaptive \
  SWEEP_N="8 32 64" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
SWEEP_POLICIES=adaptive SWEEP_N="8 32 64" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
python -m voiceagent.analysis.stalls logs/run-<id>/adaptive_n*.jsonl
```
