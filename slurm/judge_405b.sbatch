#!/usr/bin/env bash
# Offline judge with the 405B: serve it on 2 nodes (as in turbo_2node.sbatch) and grade every turn
# of the given sweeps with the same rubric as the 70B judge (voiceagent.analysis.judge).
#   RUNS="logs/run-1 logs/run-2" sbatch -A "$NERSC_ACCOUNT" slurm/judge_405b.sbatch
# Per sweep: judgments.jsonl, judgments.meta.json (judge model, Hugging Face revision, vLLM version,
# prompt SHA-256) and summary.csv rebuilt with the quality columns. Resumable: submit again and it
# skips turns already graded.
#SBATCH -J voiceagent-judge405
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 02:00:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
: "${RUNS:?set RUNS to one or more sweep directories, e.g. RUNS=\"logs/run-1 logs/run-2\"}"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export NODE3=${NODES[0]} NODE4=${NODES[1]}
LOG_DIR=logs/judge405-$SLURM_JOB_ID
mkdir -p "$LOG_DIR"
PY=$VOICEAGENT_ENV/bin/python
URL=http://$NODE3:8200

srun --overlap -N1 -n1 -w "$NODE3" --gpus-per-node=4 bash slurm/turbo_ray.sh head "$LOG_DIR" &
srun --overlap -N1 -n1 -w "$NODE4" --gpus-per-node=4 bash slurm/turbo_ray.sh worker "$LOG_DIR" &
"$PY" -m voiceagent.health --url "$URL" --timeout 3000
for R in $RUNS; do
  echo "== $R"
  ls "$R"/*_n*.jsonl >/dev/null 2>&1 || { echo "skipping $R: no sweep files"; continue; }
  "$PY" -m voiceagent.analysis.judge grade "$R"/*_n*.jsonl --eval "$DATA_DIR/eval/eval.jsonl" \
    --url "$URL" --model "$LLM_TURBO" --out "$R/judgments.jsonl"
  "$PY" -m voiceagent.analysis.summarize "$R"/*_n*.jsonl --judgments "$R/judgments.jsonl" --out "$R/summary.csv"
done
kill $(jobs -p) 2>/dev/null || true
