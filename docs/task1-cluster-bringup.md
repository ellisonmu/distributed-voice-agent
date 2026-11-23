# Task 1: Cluster bring-up

**Owner:** Ellison Murray. **Status:** done 2026-11-18.

**Done when:** a short `run_16gpu.sbatch` finishes with all three LLM tiers answering, on
the Task 2 data. Met by job `61550438`.

## Result

The short 16-GPU run (`SWEEP_N="1 8" DURATION=60`, debug queue) completed every policy at
N = 1 and 8 on Task 2's noisy caller audio and the 8,227-passage `rag_index`. Rows at N = 8:

| Policy | Turns | TTFA p50 | TTFA p95 | Tier mix (8B / 70B / 405B) |
|---|---|---|---|---|
| always_small | 17 | 0.76 s | 1.20 s | 100 / 0 / 0 % |
| adaptive | 13 | 0.83 s | 1.26 s | 69 / 31 / 0 % |
| adaptive_no_filler | 11 | 0.80 s | 1.56 s | 64 / 36 / 0 % |
| always_large | 9 | 1.03 s | 1.64 s | 0 / 100 / 0 % |
| always_turbo | 12 | 4.28 s | 7.32 s | 0 / 0 / 100 % |

Each configuration ran for 60 s, so these numbers only show the system works. They are not
results. WER was 7–12 % at N = 8 on the noisy audio (1.2 % on clean audio in the smoke test).

## What runs where

| Node | GPUs | Services | Ports |
|---|---|---|---|
| 1 | GPU 0 | Whisper small ×2, Whisper large-v3 ×2 (faster-whisper) | 9001–9004 |
| 1 | GPU 1–3 | Llama 3.1 8B ×3 (vLLM, one per GPU) + Kokoro TTS ×3 alongside | 8001–8003, 9011–9013 |
| 1 | CPU | Orchestrator, load generator, SNR estimate, RAG (FAISS + bge-small) | — |
| 2 | GPU 0–3 | Llama 3.3 70B AWQ, TP=4 | 8100 |
| 3–4 | 8 GPUs | Llama 3.1 405B AWQ INT4, TP=4 inside each node × PP=2 across them, on one Ray cluster | 8200 (node 3) |

GPU memory: about 31 of 40 GB on node 1's GPUs 1–3, about 36 of 40 GB on each 405B GPU.

## Environments on Perlmutter

| Env | Python | Contents | Why separate |
|---|---|---|---|
| vLLM | 3.13 | vLLM 0.34, Ray 2.60 | Serves all three LLMs; Ray spans nodes 3–4 |
| voiceagent | 3.12 | This repo, Kokoro, FAISS, sentence-transformers | Kokoro does not support 3.13 |
| asr | 3.12 | faster-whisper, CUDA 12 cuBLAS / cuDNN | CTranslate2 needs CUDA 12; the PyTorch build is CUDA 13 |

Models and the embedder are in `$HF_HOME` on `$SCRATCH` (about 273 GB). Jobs run with
`HF_HUB_OFFLINE=1`, so anything a job loads must be downloaded first:
`HF_HUB_OFFLINE=0 hf download <repo>`.

## Problems found and fixed

| Symptom | Cause | Fix | Commit |
|---|---|---|---|
| `pip install` fails building numpy | Kokoro requires Python < 3.13 | Create the envs with Python 3.12 | `647b2c5` |
| vLLM servers crash at start | Hugging Face rate limit (429) when three servers start together; home doesn't support `flock` (Errno 524) for compile caches | `HF_HUB_OFFLINE=1`; caches on node-local `/tmp` (`slurm/job_env.sh`) | `5a1e78d`, `31f43d3` |
| Kokoro returns HTTP 500 | Voice files not downloaded | Downloaded them | — |
| Whisper: `libcublas.so.12` not found | CUDA 12 libraries missing beside CUDA 13 PyTorch | Separate `asr` env; its libraries go on `LD_LIBRARY_PATH` | `1355a99`, `0774028` |
| 405B job fails immediately | Ray not installed in the vLLM env | Installed it; scripts stop early if `ray` is missing | `ebea896` |
| Cross-node NCCL uses `NET/Socket` (TCP) | NCCL had no Slingshot transport | Load NERSC's NCCL OFI plugin; log shows `NET/AWS` | `7c22fef` |
| 405B never stops generating; always_turbo N=8 finishes 0 turns | The AWQ checkpoint's `generation_config.json` omits `<|eot_id|>` (128009) | Serve with `--generation-config` listing 128001, 128008, 128009; bring-up test now fails unless `finish_reason` is `stop` | `2390e92` |
| RAG would fail offline | Embedder `bge-small-en-v1.5` not cached | Downloaded it | — |

## Jobs

| Job | What | Outcome |
|---|---|---|
| `61511125` | `smoke_1node`: node 1 services, short load test | Passed: 0 errors, TTFA p95 0.65 s, WER 1.2 % (clean audio) |
| `61531986` | `turbo_2node`: 405B TP=4 × PP=2 over TCP | Served; reply truncated (stop-token bug, found later) |
| `61534421` | `turbo_2node` with the OFI plugin | NCCL on Slingshot (`NET/AWS`); same truncation |
| `61546257` | Short `run_8gpu` on Task 2 data | Passed: 8 configurations, 0 errors |
| `61548237` | First short `run_16gpu` | Exposed the stop-token bug |
| `61549928` | `turbo_2node` after the fix | Passed: complete reply, `finish_reason: stop`, `NET/AWS` |
| `61550438` | Short `run_16gpu` after the fix | Passed: all 10 configurations (table above) |

## Reproduce

From the repo root on a login node, after README step 1 (setup) and with `DATA_DIR`
pointing at the Task 2 extract:

```bash
source slurm/env.sh
sbatch -q debug -t 00:30:00 -A $NERSC_ACCOUNT slurm/smoke_1node.sbatch
sbatch -q debug -t 00:30:00 -A $NERSC_ACCOUNT slurm/turbo_2node.sbatch
SWEEP_N="1 8" DURATION=60 sbatch -q debug -t 00:30:00 -A $NERSC_ACCOUNT slurm/run_8gpu.sbatch
SWEEP_N="1 8" DURATION=60 sbatch -q debug -t 00:30:00 -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
```

Checks: `turbo_2node` prints `finish_reason: stop` and `via NET/AWS`; each run's
`logs/run-<id>/summary.csv` has every policy with turns > 0. `TURBO_NCCL_SOCKET=1` forces
TCP for the E5 network comparison.

## Open items for later tasks

- **Intermittent `ReadError`:** about 1 turn in 100 loses its connection partway through a
  streamed reply, after the first sentences reached TTS. It is counted as an error. Find the
  cause before the long E4 sweep.
- **The base 8B router never chose EXPERT** in the short runs. Task 3–4's fine-tuned router
  is what should send hard questions to the 405B.
- **The latency model in `configs/cluster_16gpu.yaml` holds placeholder guesses** until E1
  calibration replaces them.
