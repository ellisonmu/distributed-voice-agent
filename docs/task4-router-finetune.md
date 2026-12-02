# Task 4: Router fine-tune

**Owner:** Ellison Murray. **Status:** done 2026-11-28. Training runs 2026-11-27 (jobs `62098508`
DDP, `62098510` FSDP); routing accuracy (job `62118930`); retrain with the loss on the decision
token (job `62121508`), scored by job `62121509`. The first FSDP adapter was served in E4 (job
`62103919`), the retrained one in E3, E5 and E6.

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

## Routing accuracy

`training/eval_router.py` sends each `val.jsonl` prompt (198 questions) to the served model at
temperature 0 and reads the first word the same way the live pipeline does. Labels come from the
405B judge (Task 3).

| Router | Accuracy | 8B vs. send up | Macro F1 | Predicted ANSWER / ESCALATE / EXPERT |
|---|---|---|---|---|
| Base 8B, prompt only | 46.5 % | 60.6 % | 0.30 | 160 / 35 / 0 (3 unparsed) |
| DDP adapter | 55.6 % | 62.6 % | 0.35 | 26 / 0 / 172 |
| FSDP adapter | 59.6 % | 66.7 % | 0.39 | 36 / 0 / 162 |
| FSDP adapter, loss on the decision token only | **74.7 %** | 79.8 % | 0.52 | 100 / 0 / 98 |

Label counts: ANSWER 92, ESCALATE 15, EXPERT 91. "8B vs. send up" scores only whether the
question stays on the 8B. Rows 1–3 are from job `62118930`, row 4 from `62121509`, which also
rescored the FSDP adapter at 60.6 % (one question differs between the two runs).

- **The first adapters learned to say EXPERT.** The loss covered the whole target (router word,
  filler line and answer), so the single router token was a small part of what was trained. Both
  predicted EXPERT for about two-thirds of ANSWER questions (FSDP: 61 of 92).
- **Training on the decision token only fixed most of that.** With the loss masked to the router
  word (`train_router.py --loss-on decision`, same data, seed and settings), ANSWER recall is 83 %
  (76 of 92) and EXPERT recall 79 % (72 of 91). Its val loss (0.324) is over one token and is not
  comparable with the earlier 0.18.
- **No router ever predicts ESCALATE correctly.** It is the rarest label (15 of 198, 8 %). The
  scheduler treats EXPERT and ESCALATE alike up to the tier choice and sends EXPERT to the 70B
  when the 405B is busy, so in practice this costs little.
- **The base 8B never says EXPERT.** Prompted alone, it keeps 81 % of questions for itself.

Limitation: the decision-loss variant was chosen after seeing the first adapters' results on the
same `val.jsonl`, so its 74.7 % is optimistic. There is no separate test split.

## Llama 3.1 70B rerun

After E8, the middle tier was switched to Llama 3.1 70B and the router set rebuilt: the 70B answers
were regenerated (job `62295988`), relabelled by the 405B (`62295989`; data in
`$DATA_DIR/distill-llama31`, 3,773 train / 198 val), and the decision-loss FSDP adapter retrained
with the same settings (`62295990`, adapter `$SCRATCH/router-fsdp-decision-llama31/adapter`).
Scored by job `62295991` on the new `val.jsonl`. This adapter is the one served in the 3.1 runs of
E2–E6.

| Router | Accuracy | 8B vs. send up | Macro F1 | Predicted ANSWER / ESCALATE / EXPERT |
|---|---|---|---|---|
| Base 8B, prompt only | 42.9 % | 60.1 % | 0.24 | 153 / 43 / 0 (2 unparsed) |
| FSDP adapter, loss on the decision token only | **76.3 %** | 78.3 % | 0.52 | 99 / 0 / 99 |

Label counts: ANSWER 94, ESCALATE 9, EXPERT 95. The fine-tuned router's ANSWER recall is 80 %
(75 of 94) and EXPERT recall 80 % (76 of 95); as before it never predicts ESCALATE, and the base 8B
never predicts EXPERT. The labels differ from the 3.3 set, so 76.3 % is not directly comparable
with 74.7 %; the same caveat about choosing the decision-loss variant on `val.jsonl` applies.

## Where the numbers are

- Perlmutter: `$SCRATCH/router-{ddp,fsdp}/` (`summary.json`, `metrics.jsonl`, `adapter/`).
  Scratch is purged after long inactivity.
- Laptop copy (gitignored): `logs/train/` holds both summaries, the per-step metrics, the
  adapter configs and the job logs.

## Reproduce

```bash
STRATEGY=ddp  sbatch -A $NERSC_ACCOUNT slurm/train.sbatch
STRATEGY=fsdp sbatch -A $NERSC_ACCOUNT slurm/train.sbatch
STRATEGY=fsdp OUT=$SCRATCH/router-fsdp-decision TRAIN_ARGS="--loss-on decision" sbatch -A $NERSC_ACCOUNT slurm/train.sbatch
sbatch -A $NERSC_ACCOUNT slurm/eval_router.sbatch
LORAS="router_dec=$SCRATCH/router-fsdp-decision/adapter" sbatch -A $NERSC_ACCOUNT slurm/eval_router.sbatch
```
