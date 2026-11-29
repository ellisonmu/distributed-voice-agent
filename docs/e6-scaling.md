# E6: 8 GPUs vs. 16 GPUs

**Owner:** Ellison Murray. **Status:** done 2026-11-28 (job `62192065`); graded by the 405B judge
2026-11-29 (job `62204366`).

**Done when:** the adaptive sweep is run on the 8-GPU layout and compared with the 16-GPU layout.

## Runs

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

## Findings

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

## Limitations

- One run per layout, 120 s per N. The quality comparison is unpaired: each run drew its own
  questions.
- The router's EXPERT label was trained to mean "the 70B gets this wrong"; on 8 GPUs those turns
  still go to the 70B.

## Reproduce

```bash
export ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router
SWEEP_POLICIES=adaptive SWEEP_N="1 8 32 64" DURATION=120 sbatch -A $NERSC_ACCOUNT slurm/run_8gpu.sbatch
python -m voiceagent.analysis.plots --summary results/e6_8gpu_62192065.csv --out-dir figures/e6
```
