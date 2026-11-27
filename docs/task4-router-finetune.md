# Task 4: Router fine-tune

**Owner:** Ellison Murray. **Status:** both training runs done 2026-11-27 (jobs `62098508` DDP,
`62098510` FSDP). Routing accuracy on `val.jsonl` and serving in a 16-GPU run (E4, job
`62103919`) are still to do.

**Done when:** the adapter is served in a 16-GPU run, and routing accuracy on `val.jsonl` is
reported for the fine-tuned and the base 8B.

## Setup

LoRA on Llama 3.1 8B Instruct (`meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f2…`), using
`training/train_router.py` on the Task 3 dataset (3,771 train / 198 val). Both runs used the
same data, seed and hyperparameters on one node with 4 A100 40 GB GPUs; only the parallelism
differed.

| Setting | Value |
|---|---|
| LoRA | rank 16, alpha 32, every attention and MLP projection; base weights frozen in bf16 |
| Optimizer steps | 118 (1 epoch) |
| Batch | 1 per GPU × 4 GPUs × 8 gradient accumulation = 32 examples per step |
| Learning rate | 2e-4, linear decay to 0 |
| Max length | 2,048 tokens |
| Seed | 0 |

## Result: DDP vs. FSDP (E5 training comparison)

| | DDP | FSDP |
|---|---|---|
| Wall time (job) | 8 min 48 s | 22 min 44 s |
| Mean throughput | 7,678 tokens/s | 2,723 tokens/s |
| Peak GPU memory | 18.2 GB | 9.6 GB |
| Final train loss (step 118) | 0.211 | 0.211 |
| Val loss | 0.1767 | 0.1758 |

- **FSDP halves memory per GPU and is 2.8× slower.** DDP keeps a full copy of the frozen 8B on
  every GPU and only all-reduces the small LoRA gradients. FSDP shards the weights and must
  all-gather them for every forward and backward pass. With LoRA, the trained parameters are a
  tiny share of the model, so DDP's communication is cheap and FSDP's is not.
- **Both learned the same thing.** The loss curves match to within 0.005 at every logged step
  (0.457 → 0.211), and the val losses differ by 0.001. The choice of parallelism changes cost,
  not the model.
- FSDP is the one to use when the model does not fit on one GPU. Here it does, so DDP is the
  faster choice. The FSDP adapter is the one served in E4, as planned in the README.

Loss by step (both runs): 10: 0.457, 20: 0.293, 30: 0.26, 40: 0.25, 50: 0.247, 60: 0.25,
70: 0.224, 80: 0.227, 90: 0.223, 100: 0.225, 110: 0.221, 118: 0.211.

## Where the numbers are

- Perlmutter: `$SCRATCH/router-{ddp,fsdp}/` (`summary.json`, `metrics.jsonl`, `adapter/`).
  Scratch is purged after long inactivity.
- Laptop copy (gitignored): `logs/train/` holds both summaries, the per-step metrics, the
  adapter configs and the job logs.

## Reproduce

```bash
STRATEGY=ddp  sbatch -A $NERSC_ACCOUNT slurm/train.sbatch
STRATEGY=fsdp sbatch -A $NERSC_ACCOUNT slurm/train.sbatch
```
