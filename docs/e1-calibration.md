# E1: Calibration

**Owner:** Ellison Murray. **Status:** done 2026-11-26 (job `62051673`).

**Done when:** the scheduler's latency model is fitted from the full 16-GPU system, and WER by
noise level is known for each Whisper size.

## Run

`SWEEP_POLICIES="always_small always_large always_turbo" SWEEP_N="1 8 32"` on the 16-GPU
layout, base 8B router, 180 s per configuration after 30 s warm-up, 44 min in total. Every turn
used one fixed path, so each stage's latency is measured without routing in the way.

| Policy | N | Turns | Errors | TTFA p50 | TTFA p95 | TTFA ≤ 1 s | Stalled | WER |
|---|---|---|---|---|---|---|---|---|
| always_small | 1 | 6 | 0 | 0.87 s | 1.15 s | 83 % | 0 % | 16.7 % |
| always_small | 8 | 47 | 0 | 0.80 s | 1.26 s | 81 % | 0 % | 11.4 % |
| always_small | 32 | 192 | 0 | 0.78 s | 1.14 s | 84 % | 0 % | 10.3 % |
| always_large | 1 | 4 | 0 | 0.92 s | 1.44 s | 75 % | 0 % | 11.1 % |
| always_large | 8 | 32 | 0 | 1.12 s | 1.73 s | 41 % | 0 % | 6.8 % |
| always_large | 32 | 131 | 0 | 1.08 s | 1.91 s | 41 % | 0 % | 6.6 % |
| always_turbo | 1 | 4 | 0 | 2.17 s | 3.02 s | 0 % | 0 % | 11.1 % |
| always_turbo | 8 | 38 | 0 | 2.54 s | 3.91 s | 0 % | 0 % | 6.6 % |
| always_turbo | 32 | 118 | 0 | 5.75 s | 17.84 s | 0 % | **25 %** | 6.8 % |

- **No errors in 572 turns.** The ReadError fixed in `4f7b418` did not recur.
- **The 405B saturates at 32 callers.** TTFA p95 rose to 17.8 s and a quarter of replies stalled
  mid-sentence. The 8B and 70B held up at 32 callers.
- N = 1 rows have 4–6 turns each and are noisy.

## Latency model

Output: `configs/latency_16gpu.json`, which `configs/cluster_16gpu.yaml` now loads. Each stage is
`latency = base + per_inflight × requests already in flight`:

| Stage | Base | Per request in flight | Samples used | Fitted up to |
|---|---|---|---|---|
| ASR small | 0.101 s | 0.024 s | 244 | 1 in flight |
| ASR large | 0.221 s | 0.073 s | 206 | 1 |
| 8B first sentence | 0.315 s | 0.024 s | 245 | 4 |
| 70B first sentence | 0.580 s | 0.023 s | 157 | 4 |
| 405B first sentence | 1.623 s | 0.425 s | 41 | 2 |
| TTS | 0.167 s | 0.055 s | 1,532 | 4 |

**Fitting method changed** (`voiceagent/analysis/calibrate.py`). The original least-squares fit
over every sample gave the 405B a base of 3.99 s. With `max_wait_s` = 4.0 s, the scheduler would
then never have sent a question to the 405B. That figure was wrong: the measured 405B first
sentence at no load is about 1.8 s. The overloaded 32-caller run produced scattered
3–13 s samples at high in-flight counts and dragged the line up. The fit now:

1. leaves out runs where more than 5 % of turns stalled (only `always_turbo` at N = 32);
2. fits the line to the median latency at each in-flight count with at least 5 samples.

With this model, an EXPERT question goes to the 405B while it has up to about 3 requests in
flight, and to the 70B beyond that. **Limitation:** the 405B line rests on 41 samples at 0–2 in
flight. Above that, the model is an extrapolation.

## ASR: WER by noise level

Pooled over all runs. Each policy fixes the Whisper size: `always_small` uses small; the others
use large-v3.

| Injected noise | Whisper small | Whisper large-v3 | Difference |
|---|---|---|---|
| clean | 8.0 % (377 words) | 5.6 % (391) | 2.4 pts |
| 20 dB | 11.1 % (287) | 6.9 % (378) | 4.2 |
| 10 dB | 10.2 % (384) | 5.3 % (673) | 4.9 |
| 5 dB | 10.6 % (415) | 7.1 % (495) | 3.5 |
| 0 dB | 13.7 % (336) | 9.3 % (504) | 4.4 |

- Large-v3 is better at every noise level, by 2–5 points. Small gets clearly worse only at 0 dB.
- Large-v3 costs about 0.12 s more at no load, and its latency grows three times faster with load
  (0.073 vs. 0.024 s per request).
- The blind SNR estimate tracks the injected level: medians of about −1 to 1 dB at 0 dB, 6 dB at
  5 dB, 11 dB at 10 dB and 23–26 dB at 20 dB.

**Switch threshold: kept at 10 dB.** Per cell, 300–700 words is too few to place the threshold
precisely. Small's WER at 5, 10 and 20 dB is within a point (10.2–11.1 %), and only 0 dB stands
out. A threshold near 5 dB would send fewer turns to the slower model at little WER cost, but this
data cannot separate 5 dB from 10 dB. Changing it would add a variable before E4.

## Reproduce

```bash
SWEEP_POLICIES="always_small always_large always_turbo" SWEEP_N="1 8 32" \
  sbatch -A $NERSC_ACCOUNT slurm/run_16gpu.sbatch
python -m voiceagent.analysis.calibrate logs/run-<id>/always_*_n*.jsonl --out configs/latency_16gpu.json
python -m voiceagent.analysis.summarize logs/run-<id>/always_*_n*.jsonl --out logs/run-<id>/summary.csv \
  --asr-out logs/run-<id>/asr_breakdown.csv
```
