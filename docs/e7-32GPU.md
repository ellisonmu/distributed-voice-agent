# E7: High-Load Scaling (N = 8 to 128)

**Owner:** Lukas Arteni.  (job `62859123`)

**Done when:** the adaptive policy sweep is run up to 128 concurrent callers (`N = 8, 32, 64, 128`) and latency, stall rate, and quality degradation under load are characterized.

## Runs

Adaptive policy on the 16-GPU layout, `N` = 8, 32, 64, 128, with the 12 fixed filler lines and Llama 3.1 70B / 405B tiers, graded by the 405B judge. 

| Policy | N | Turns | TTFA p50 | TTFA p95 | TTFA ≤ 1 s | TTSA p50 / p95 | Stalled | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 8 | 24 | 0.28 s | 0.88 s | 100.0 % | 2.45 / 3.83 s | 46.0 % | 0.790 |
| adaptive | 32 | 63 | 0.32 s | 0.94 s | 97.1 % | 2.31 / 3.80 s | 40.5 % | 0.746 |
| adaptive | 64 | 115 | 0.38 s | 1.02 s | 93.3 % | 2.12 / 3.76 s | 33.1 % | 0.686 |
| adaptive | 128 | 219 | 0.49 s | 1.18 s | 85.6 % | 1.75 / 3.67 s | 18.4 % | 0.568 |

## Findings

- **First-audio latency degrades steadily with concurrency and crosses the 1.0 s p95 target between 32 and 64 callers.** TTFA p50 rises from 0.28 s at `N = 8` to 0.49 s at `N = 128`, while TTFA p95 increases from 0.88 s to 1.18 s (+0.30 s). The share of turns meeting the 1.0 s TTFA target drops from 100.0 % at 8 callers to 93.3 % at 64 and 85.6 % at 128.
- **Answer latency and post-filler stalls decrease as load rises.** TTSA p50 drops by 0.70 s from `N = 8` (2.45 s) to `N = 128` (1.75 s), and TTSA p95 edges down from 3.83 s to 3.67 s. Over the same range, the stalled-turn rate falls by more than half, from 46.0 % to 18.4 %. Under higher concurrency, the adaptive policy shifts traffic away from the slower 405B tier toward faster tiers, trading answer depth for lower wait times.
- **Quality drops monotonically with load, losing 0.222 points from 8 to 128 callers.** Mean quality falls from 0.790 at `N = 8` to 0.746 at `N = 32` (−0.044), 0.686 at `N = 64` (−0.104), and 0.568 at `N = 128` (−0.222). The steepest per-caller-doubling drop occurs between 64 and 128 callers (−0.118).
- **Completed turns scale sub-linearly with caller count.** Increasing callers 16× (from 8 to 128) increases completed turns by 9.1× (from 24 to 219), reflecting rising queuing and first-audio overhead at high concurrency.

## Limitations

- One run per `N`; quality comparisons across loads are unpaired (each `N` draws its own questions).
- The router does not account for the load on each of the 16-GPU subsections. It assigns to subsection A, then B, then A, continued. This was to accurately respresent how our agent would scale, but is not the best scaling method.

## Reproduce

```bash
export ROUTER_LORA=$SCRATCH/router-fsdp-decision/adapter LLM_ROUTER=router
SWEEP_POLICIES=adaptive SWEEP_N="8 32 64 128" DURATION=120 sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
python -m voiceagent.analysis.plots --summary results/e7_<JOB_ID>.csv --out-dir figures/e7
```