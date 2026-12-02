# E5: Parallelism layouts

**Owner:** Ellison Murray. **Status:** rerun with Llama 3.1 70B 2026-11-30 (jobs `62295995`,
`62295996`, `62295997`), graded 2026-12-01 (job `62295999`). First run with Llama 3.3 70B 2026-11-28
(jobs `62192066`, `62192068`, `62192888`; `62192067` failed), graded 2026-11-29 (job `62204366`). The training half of E5
(DDP vs. FSDP) is in `docs/task4-router-finetune.md`.

**Done when:** each alternative layout is run at 32 callers and compared with the default 16-GPU
layout.

## Llama 3.1 70B rerun (current results)

The large tier is Llama 3.1 70B (`hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4`), the same generation as the 405B, replacing Llama 3.3 70B after E8 found the 3.3 70B matched the 405B. The router was retrained on labels from the new 70B (decision-token loss; 76.3 % routing accuracy against 42.9 % for the base 8B on 198 validation questions, job `62295991`). All runs use the 12 fixed filler lines, 120 s per N, and were graded by the 405B judge (job `62295999`). Tables: `results/llama31/`. Reproduce: `bash slurm/rerun_llama31.sh` submits every run
and the judge. The limitations of the first run below (one run per point, 120 s) apply here too.

Adaptive policy, `N` = 1 and 32, one setting changed per run. The baseline is the 32-caller adaptive
row of E4 (job `62295993`). The 405B at TP=8 across two nodes failed in the first run and was not
rerun. N = 1 rows (2 turns) are left out.

| Layout (change from default) | Job | Turns | TTFA p95 | TTFA ≤ 1 s | TTSA p50 / p95 | 8B / 70B / 405B | Stalled | Mid-answer, 405B turns | Quality |
|---|---|---|---|---|---|---|---|---|---|
| Default | `62295993` | 87 | 1.13 s | 87 % | 2.00 / 5.20 s | 44 / 18 / 38 % | 29 % | 0 % | 0.65 |
| 70B at TP=2 | `62295995` | 88 | 1.17 s | 89 % | 2.01 / 6.12 s | 42 / 23 / 35 % | 35 % | 3 % | 0.64 |
| 405B at TP=2 × PP=4 | `62295996` | 90 | 1.13 s | 90 % | 1.86 / 8.51 s | 42 / 31 / 27 % | 27 % | 38 % | 0.63 |
| One 8B replica instead of three | `62295997` | 87 | 1.22 s | 84 % | 2.04 / 4.46 s | 44 / 17 / 39 % | 31 % | 3 % | 0.64 |

Paired differences use only questions answered in both runs (per-question mean score), with a sign-flip permutation test (5,000 draws); p-values are not corrected for multiple comparisons. Against the default, the differences are −0.02 for each layout (p = 0.39, 0.55, 0.55).

### Findings

- **The 405B at TP=2 × PP=4 again gives the slowest answers.** TTSA p95 rose from 5.2 s to 8.5 s,
  and 38 % of its 405B turns paused mid-answer (default: 0 %). The scheduler moved load to the 70B
  (31 % of turns against 18 %).
- **The 70B at TP=2 and a single 8B replica show no clear cost at 32 callers.** TTFA p95 is within
  0.1 s of the default; TTSA p95 is 0.9 s higher for the 70B at TP=2 and 0.7 s lower with one 8B
  replica, both within what one run of about 90 turns can resolve.
- **Quality did not change with the layout.** Every layout scores within 0.02 of the default.
- The ranking of layouts is the same as with Llama 3.3 70B.

## Llama 3.3 70B results (fallback)

The first version of this experiment, kept for comparison. Its router was trained on labels from the 3.3 70B.

### Runs

Adaptive policy, decision-loss router, fixed filler, `N` = 1 and 32, 120 s each. One setting
changes per run. The baseline is the 32-caller row of E3 (job `62192063`), which used the same
router, filler and duration on the default layout:

- 8B: three replicas, one GPU each (node 1);
- 70B AWQ: TP=4 on one node (node 2);
- 405B AWQ INT4: TP=4 inside each node × PP=2 across nodes 3–4, one Ray cluster.

The N = 1 rows have 2 turns each and are left out.

| Layout (change from default) | Job | Turns | TTFA p95 | TTFA ≤ 1 s | TTSA p50 / p95 | 8B / 70B / 405B | Stalled | Mid-answer, 405B turns | Quality |
|---|---|---|---|---|---|---|---|---|---|
| Default | `62192063` | 83 | 1.19 s | 83 % | 1.99 / 4.40 s | 46 / 18 / 36 % | 30 % | 7 % | 0.67 |
| 70B at TP=2 (2 of node 2's GPUs) | `62192066` | 84 | 1.15 s | 86 % | 1.95 / 4.99 s | 46 / 14 / 39 % | 29 % | 0 % | 0.66 |
| 405B at TP=2 × PP=4 | `62192068` | 81 | 1.14 s | 83 % | 1.97 / 9.24 s | 46 / 32 / 22 % | 22 % | 28 % | 0.67 |
| One 8B replica instead of three | `62192888` | 82 | 1.31 s | 82 % | 2.10 / 5.12 s | 46 / 15 / 39 % | 32 % | 0 % | 0.65 |
| 405B at TP=8 across 2 nodes | `62192067` | — | failed | | | | | | |

"Stalled" counts any silence over 150 ms between clips; nearly all of it is the wait after the
filler line (`docs/e3-router-filler.md`). "Mid-answer, 405B turns" is the share of 405B-answered
turns with a gap inside the answer (`voiceagent/analysis/stalls.py`).

Figure: `figures/e5_layouts.png`, from `python -m voiceagent.analysis.compare --out-dir figures`.

### Findings

- **TP=2 × PP=4 for the 405B doubles the tail time to the answer.** TTSA p95 rose from 4.4 s to
  9.2 s, and 28 % of the 405B's turns had a gap inside the answer (default: 7 %). Each token now
  passes through four pipeline stages, and with TP=2 each stage does twice the work per GPU, so
  decoding is slower per caller. Requests stay in flight longer, so the scheduler (which sends a
  turn to the 405B only while it has about 2 or fewer in flight) used it less: 22 % of turns
  against 36 %. The 70B took the rest. Quality did not change (0.67).
- **The 70B at TP=2 shows no measurable cost at 32 callers.** It answered only 14–18 % of turns,
  a load that half a node handles. The difference would show at higher load
  or with always_large; that was not run.
- **One 8B replica is enough at 32 callers, barely.** TTFA p95 rose from 1.19 s to 1.31 s and
  TTFA ≤ 1 s fell by one point. The 8B serves every router call plus 46 % of answers, so it is the
  first tier to need a second replica as load grows. 64 callers was not run on this layout.
- **TP=8 across two nodes failed to start.** vLLM crashed during CUDA graph capture with
  `NCCL error: unhandled cuda error` on a cross-node tensor-parallel worker, after 40 minutes of
  loading; the Ray cluster was lost with it. It was not retried. Tensor parallelism needs about two
  all-reduces per layer (126 layers for the 405B) for every token, which on NVLink inside a node is
  cheap and over Slingshot between nodes is not. Pipeline parallelism crosses the node boundary
  once per stage per token. The default layout keeps TP inside each node and PP across nodes for
  that reason.

### Limitations

- One run per layout at one load level (32 callers), about 80 turns each. Differences in TTFA p95
  under about 0.1 s and in quality under about 0.1 are within run-to-run noise.
- The scheduler's latency model was fitted on the default layout (E1) and not refitted per layout,
  so on the PP=4 run it underestimated the 405B's latency.

### Reproduce

```bash
export ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router
LARGE_TP=2            SWEEP_POLICIES=adaptive SWEEP_N="1 32" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
TURBO_TP=2 TURBO_PP=4 SWEEP_POLICIES=adaptive SWEEP_N="1 32" sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
CONFIG=configs/cluster_16gpu_1small.yaml SWEEP_POLICIES=adaptive SWEEP_N="1 32" \
  sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
```
