#!/usr/bin/env bash
# Second-judge check of the 405B's verdicts on the sweeps: serve the 70B on one node and regrade
# N random judged turns per answering tier (small / large / turbo) with the same rubric. Reports
# agreement, Cohen's kappa and each judge's mean score per tier, which shows whether the 405B is
# lenient on the answers its own tier gave.
#   RUNS="logs/run-1 logs/run-2" sbatch -A "$NERSC_ACCOUNT" --dependency=afterany:<judge405 job> \
#     slurm/judge_crosscheck_70b.sbatch
# Writes $OUT/crosscheck.jsonl, crosscheck.meta.json and crosscheck.report.json. Resumable.
#SBATCH -J voiceagent-judgecc
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 00:45:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
: "${RUNS:?set RUNS to the judged sweep directories}"
OUT=${OUT:-logs/judge-crosscheck}
LOG_DIR=logs/judgecc-$SLURM_JOB_ID
mkdir -p "$OUT" "$LOG_DIR"
PY=$VOICEAGENT_ENV/bin/python
URL=http://$(hostname):8100

bash slurm/node2_llm.sh "$LOG_DIR" &
"$PY" -m voiceagent.health --url "$URL" --timeout 1800
# shellcheck disable=SC2086
"$PY" -m voiceagent.analysis.judge crosscheck $RUNS --eval "$DATA_DIR/eval/eval.jsonl" \
  --url "$URL" --model "$LLM_LARGE" --out "$OUT/crosscheck.jsonl" --n-per-tier "${N_PER_TIER:-50}"
kill $(jobs -p) 2>/dev/null || true
