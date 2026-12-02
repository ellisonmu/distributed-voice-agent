# E3: Router and filler

**Owner:** Ellison Murray. **Status:** rerun with Llama 3.1 70B 2026-11-30 (jobs `62295992`,
`62295993`), graded 2026-12-01 (job `62295999`). First run with Llama 3.3 70B 2026-11-28 (jobs
`62192063`, `62192064`), graded 2026-11-29 (job `62204366`).

**Done when:** the adaptive policy is compared with the fine-tuned and the base router, and the
effect of the filler is measured.

## Llama 3.1 70B rerun (current results)

The large tier is Llama 3.1 70B (`hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4`), the same generation as the 405B, replacing Llama 3.3 70B after E8 found the 3.3 70B matched the 405B. The router was retrained on labels from the new 70B (decision-token loss; 76.3 % routing accuracy against 42.9 % for the base 8B on 198 validation questions, job `62295991`). All runs use the 12 fixed filler lines, 120 s per N, and were graded by the 405B judge (job `62295999`). Tables: `results/llama31/`. Reproduce: `bash slurm/rerun_llama31.sh` submits every run
and the judge. The limitations of the first run below (one run per point, 120 s) apply here too.

Adaptive policy on the 16-GPU layout. The fine-tuned router rows are E4's adaptive rows (job
`62295993`), which use the same router, filler and duration. The base-router run is job `62295992`.

| | N | Turns | TTFA p50 / p95 | TTFA ≤ 1 s | TTSA p50 / p95 | 8B / 70B / 405B | Stalled | Quality |
|---|---|---|---|---|---|---|---|---|
| Fine-tuned router | 8 | 24 | 0.28 / 0.88 s | 100 % | 2.45 / 3.83 s | 25 / 0 / 75 % | 46 % | 0.79 |
| Fine-tuned router | 32 | 87 | 0.40 / 1.13 s | 87 % | 2.00 / 5.20 s | 44 / 18 / 38 % | 29 % | 0.65 |
| Fine-tuned router | 64 | 204 | 0.37 / 1.20 s | 87 % | 1.99 / 3.84 s | 39 / 41 / 21 % | 15 % | 0.60 |
| Base router | 8 | 25 | 0.67 / 1.15 s | 88 % | 0.81 / 2.39 s | 68 / 32 / 0 % | 0 % | 0.70 |
| Base router | 32 | 103 | 0.71 / 1.19 s | 86 % | 0.91 / 2.34 s | 73 / 27 / 0 % | 0 % | 0.62 |
| Base router | 64 | 212 | 0.79 / 1.37 s | 75 % | 0.98 / 2.35 s | 76 / 24 / 0 % | 0 % | 0.61 |

Stall split (`results/llama31/stalls.csv`): for the fine-tuned router, the silence after the filler
accounts for 46 %, 29 % and 14 % of turns (gap p95 2.1, 3.2 and 2.3 s); gaps inside the answer occur
in 0 %, 0 % and 1 % of turns. The base router never stalls.

Paired differences use only questions answered in both runs (per-question mean score), with a sign-flip permutation test (5,000 draws); p-values are not corrected for multiple comparisons.

### Findings

- **The fine-tuned router scores higher than the base router at 8 callers, but not measurably at
  32 or 64.** On matched questions the difference is +0.12 (p = 0.12), +0.03 (p = 0.36) and +0.01
  (p = 0.66) at 8, 32 and 64 callers.
- **The routers behave as in the first run.** The fine-tuned router outputs only ANSWER or EXPERT;
  the scheduler sends EXPERT turns to the 70B when the 405B is busy. The base router outputs only
  ANSWER or ESCALATE, so it never uses the 405B and keeps 68–76 % of turns on the 8B.
- **The base router is faster to the answer and slower to the first sound.** TTSA p50 is 0.8–1.0 s
  (fine-tuned: 2.0–2.5 s), but its first audio is the 8B answer itself, with no filler, so TTFA ≤ 1 s
  falls to 75 % at 64 callers (fine-tuned: 87 %).
- **The stalls are still the wait after the filler.** Almost every stalled turn with the
  fine-tuned router is the post-filler silence; mid-answer gaps reach 1 % of turns at 64 callers.

## Llama 3.3 70B results (fallback)

The first version of this experiment, kept for comparison. Its router was trained on labels from the 3.3 70B.

### Runs

Adaptive policy on the 16-GPU layout, `N` = 8, 32, 64, 120 s each. Both runs use the 12 fixed
filler lines (`voiceagent/filler.py`, at most 6 words). E4's adaptive rows are the earlier
version: the first FSDP adapter and generated filler. Routing accuracy is from Task 4 on the
198-question `val.jsonl`.

| Router | Routing accuracy | Job |
|---|---|---|
| Base 8B, prompt only | 46.5 % | `62192064` |
| FSDP adapter, loss on the whole target (E4) | 59.6 % | `62103919` |
| FSDP adapter, loss on the decision token only | 74.7 % | `62192063` |

### Results at 64 callers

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

### Findings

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

### Stall split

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

### Limitations

- The decision-loss variant was chosen after seeing its accuracy on the same `val.jsonl`, so 74.7 %
  is optimistic.
- One run per router, 120 s per N.
- E4 and the decision-loss run differ in both router and filler; the TTSA drop is attributed to
  the filler because TTSA depends on the filler's length and the router mix moved turns toward the
  8B, which has no filler at all.

### Reproduce

```bash
ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router SWEEP_POLICIES=adaptive \
  SWEEP_N="8 32 64" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
SWEEP_POLICIES=adaptive SWEEP_N="8 32 64" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
python -m voiceagent.analysis.stalls logs/run-<id>/adaptive_n*.jsonl
```
