# Results

One `summary.csv` per Perlmutter run (`voiceagent.analysis.summarize`), named by experiment and
Slurm job ID. Runs are 120 s per caller count with the bank filler unless noted. The `judged`,
`quality`, `unsafe` and `filler_claims` columns come from the 405B judge (job 62204366,
`slurm/judge_405b.sbatch`). A 70B second judge regraded 50 turns per tier (job 62204367): kappa 0.64
overall (8B answers 0.75, 70B 0.49, 405B 0.68); the 405B scores 0.08 higher than the 70B on every
tier, including its own, so it is uniformly more lenient rather than lenient on its own answers.

| File | Experiment | Setup |
|---|---|---|
| `e4_policies_62103919.csv` | E4 | 16 GPUs, all policies, FSDP router (target loss), generated filler |
| `e3_router_decision_loss_62192063.csv` | E3 | adaptive, FSDP router trained with loss on the decision token |
| `e3_router_base_62192064.csv` | E3 | adaptive, base 8B as router (prompt only) |
| `e2_rag_off_62192070.csv` | E2 | adaptive, retrieval off |
| `e5_70b_tp2_62192066.csv` | E5 | 70B at TP=2 |
| `e5_405b_tp2pp4_62192068.csv` | E5 | 405B at TP=2 x PP=4 |
| `e5_one_small_replica_62192888.csv` | E5 | one 8B replica instead of three |
| `e6_8gpu_62192065.csv` | E6 | 8-GPU layout (no 405B) |
| `e7_32gpu_asr_by_snr_62859123.csv` | E7 | 32-GPU layout |

E5 with the 405B at TP=8 across two nodes (job 62192067) failed during CUDA graph capture of the
cross-node all-reduce and has no results.

`stalls.csv` splits each run's stalls into the silence after the filler line and gaps inside the
answer (`voiceagent/analysis/stalls.py`). Comparison figures: `python -m voiceagent.analysis.compare
--results results --out-dir figures`.
