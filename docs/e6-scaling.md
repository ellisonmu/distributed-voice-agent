# E6: 8 GPUs vs. 16 GPUs

**Owner:** Ellison Murray. **Status:** rerun with Llama 3.1 70B 2026-11-30 (job `62295998`), graded
2026-12-01 (job `62295999`). First run with Llama 3.3 70B 2026-11-28 (job `62192065`), graded
2026-11-29 (job `62204366`).

**Done when:** the adaptive sweep is run on the 8-GPU layout and compared with the 16-GPU layout.

## Llama 3.1 70B rerun (current results)

The large tier is Llama 3.1 70B (`hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4`), the same generation as the 405B, replacing Llama 3.3 70B after E8 found the 3.3 70B matched the 405B. The router was retrained on labels from the new 70B (decision-token loss; 76.3 % routing accuracy against 42.9 % for the base 8B on 198 validation questions, job `62295991`). All runs use the 12 fixed filler lines, 120 s per N, and were graded by the 405B judge (job `62295999`). Tables: `results/llama31/`. Reproduce: `bash slurm/rerun_llama31.sh` submits every run
and the judge. The limitations of the first run below (one run per point, 120 s) apply here too.

Adaptive policy, `N` = 1, 8, 32, 64. **8 GPUs** (job `62295998`): node 1 with ASR, three 8B
replicas and TTS; node 2 with the 70B at TP=4; EXPERT turns go to the 70B. **16 GPUs**: the adaptive
rows of E4 (job `62295993`). N = 1 is left out.

| GPUs | N | Turns | TTFA p95 | TTFA ≤ 1 s | TTSA p50 / p95 | 8B / 70B / 405B | Stalled | Turns/min | Quality |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 8 | 26 | 0.88 s | 100 % | 1.97 / 2.39 s | 27 / 73 / 0 % | 0 % | 17 | 0.60 |
| 16 | 8 | 24 | 0.88 s | 100 % | 2.45 / 3.83 s | 25 / 0 / 75 % | 46 % | 16 | 0.79 |
| 8 | 32 | 99 | 1.17 s | 88 % | 1.92 / 2.58 s | 39 / 61 / 0 % | 0 % | 66 | 0.58 |
| 16 | 32 | 87 | 1.13 s | 87 % | 2.00 / 5.20 s | 44 / 18 / 38 % | 29 % | 58 | 0.65 |
| 8 | 64 | 209 | 1.20 s | 89 % | 1.94 / 2.54 s | 39 / 61 / 0 % | 0.5 % | 139 | 0.58 |
| 16 | 64 | 204 | 1.20 s | 87 % | 1.99 / 3.84 s | 39 / 41 / 21 % | 15 % | 136 | 0.60 |

Paired differences use only questions answered in both runs (per-question mean score), with a sign-flip permutation test (5,000 draws); p-values are not corrected for multiple comparisons.

| Matched questions | 8 callers | 32 callers | 64 callers |
|---|---|---|---|
| Questions | 21 | 86 | 199 |
| 16 GPUs − 8 GPUs | +0.19 (95 % CI 0.07 to 0.33, p = 0.020) | +0.05 (0.01 to 0.10, p = 0.017) | +0.03 (0.01 to 0.05, p = 0.044) |

### Findings

- **With Llama 3.1 70B, adding the 405B raises quality at every load, most at low load.** On
  matched questions the 16-GPU layout scores 0.19, 0.05 and 0.03 higher at 8, 32 and 64 callers.
  The gain shrinks as the 405B's share falls from 75 % to 21 %.
- **First audio and throughput are the same on both layouts.** TTFA p95 is within 0.04 s at every
  N, and turns/min is set by the closed-loop callers.
- **The cost is the time to the answer.** TTSA p95 is 3.8–5.2 s on 16 GPUs against 2.4–2.6 s on 8,
  and 15–46 % of 16-GPU turns wait in silence after the filler; on 8 GPUs, 1 turn in 209 stalls.
- **The gap is larger than with Llama 3.3 70B** (where it was within noise) mainly because the
  8-GPU system scores lower: 0.58–0.60 against 0.64–0.75 with 3.3. The 16-GPU scores changed less.
- The judge flagged one 8-GPU answer at 64 callers as unsafe (an 8B answer judged incorrect). It
  has not been checked by hand.

## Llama 3.3 70B results (fallback)

The first version of this experiment, kept for comparison. Its router was trained on labels from the 3.3 70B.

### Runs

Adaptive policy, decision-loss router, fixed filler, `N` = 1, 8, 32, 64, 120 s each.

- **8 GPUs** (`configs/cluster_8gpu.yaml`, 2 nodes): node 1 runs ASR, three 8B replicas and TTS;
  node 2 runs the 70B at TP=4. No 405B: EXPERT turns go to the 70B.
- **16 GPUs**: E3's decision-loss run (job `62192063`): the same two nodes plus the 405B on
  nodes 3–4 (TP=4 × PP=2).

The N = 1 row has 2 turns and is left out.

| GPUs | N | Turns | TTFA p95 | TTFA ≤ 1 s | TTSA p50 / p95 | 8B / 70B / 405B | Stalled | Turns/min | Quality |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 8 | 20 | 0.96 s | 95 % | 2.04 / 2.57 s | 30 / 70 / 0 % | 0 % | 13 | 0.75 |
| 16 | 8 | 21 | 0.81 s | 100 % | 2.41 / 4.35 s | 29 / 0 / 71 % | 57 % | 14 | 0.76 |
| 8 | 32 | 83 | 1.25 s | 84 % | 1.88 / 2.56 s | 46 / 54 / 0 % | 0 % | 55 | 0.64 |
| 16 | 32 | 83 | 1.19 s | 83 % | 1.99 / 4.40 s | 46 / 18 / 36 % | 30 % | 55 | 0.67 |
| 8 | 64 | 175 | 1.09 s | 90 % | 1.87 / 2.53 s | 43 / 57 / 0 % | 0 % | 117 | 0.64 |
| 16 | 64 | 179 | 1.15 s | 91 % | 1.93 / 4.85 s | 43 / 34 / 23 % | 20 % | 119 | 0.65 |

Figure: `figures/e6_scaling.png`, from `python -m voiceagent.analysis.compare --out-dir figures`.
Quality error bars are an upper bound on one standard error.

### Findings

- **Up to 64 callers, the 8-GPU layout matches the 16-GPU one on first-audio latency and
  throughput.** TTFA p95 is within 0.15 s and turns/min within 2 at every N. Both are closed-loop
  runs with the same number of callers, so throughput is set by the callers, not by the servers.
- **Without the 405B, the answer arrives sooner and never stalls.** TTSA p95 is 2.5–2.6 s on 8
  GPUs against 4.4–4.9 s on 16, and no turn has a silence after the filler. On 16 GPUs, 84 of the
  90 stalled turns were answered by the 405B and 6 by the 70B.
- **The 405B's quality gain is not visible at this sample size.** Quality is 0.64–0.75 on 8 GPUs
  and 0.65–0.76 on 16, within about one standard error (0.03 at 64 callers, 0.05 at 32) at each N.
  The 405B answered 23–71 % of turns and adds 8 GPUs. In E4, always_turbo scored 0.79 at
  8 callers against 0.72 for always_large, again within noise (about 20 turns each).
- What the 16-GPU layout adds is capacity for the hardest questions at low load; these runs do not
  show that it raises average quality on MedQuAD questions. A larger set of hard questions, judged
  per question across the two layouts, would be needed to measure it.

### Limitations

- One run per layout, 120 s per N. The quality comparison is unpaired: each run drew its own
  questions.
- The router's EXPERT label was trained to mean "the 70B gets this wrong"; on 8 GPUs those turns
  still go to the 70B.

### Reproduce

```bash
export ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router
SWEEP_POLICIES=adaptive SWEEP_N="1 8 32 64" DURATION=120 sbatch -A $NERSC_ACCOUNT slurm/run_8gpu.sbatch
python -m voiceagent.analysis.plots --summary results/e6_8gpu_62192065.csv --out-dir figures/e6
```
