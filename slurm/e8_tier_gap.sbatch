#!/usr/bin/env bash
# E8: paired 70B vs. 405B comparison with and without RAG, offline (voiceagent/analysis/tier_gap.py).
# Node 1 serves the 70B (TP=4); nodes 2-3 serve the 405B (TP=4 x PP=2) as in turbo_2node.sbatch.
# Both models answer the same questions in both conditions, then each model judges every answer.
#   sbatch -A "$NERSC_ACCOUNT" slurm/e8_tier_gap.sbatch            # N=400 by default
# Writes $WORK (default logs/e8-<job>): questions, answers_*, judgments_*, report.json. Resumable:
#   WORK=logs/e8-<job> sbatch -A "$NERSC_ACCOUNT" slurm/e8_tier_gap.sbatch
# (The first two jobs, 62254624 and 62270677, ran when this was numbered E7, so their folders are logs/e7-*.)
# Another 70B against the same 405B answers: LARGE_MODEL picks the 70B (judge "70b" is then that
# model); REUSE copies the questions, the 405B's answers and the 405B judge's grades of them.
#   LARGE_MODEL=hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4 REUSE=logs/e7-62254624 \
#     sbatch -A "$NERSC_ACCOUNT" slurm/e8_tier_gap.sbatch
#SBATCH -J voiceagent-e8
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export NODE2=${NODES[0]} NODE3=${NODES[1]} NODE4=${NODES[2]}
WORK=${WORK:-logs/e8-$SLURM_JOB_ID}
LOG_DIR=$WORK/server-logs-$SLURM_JOB_ID
mkdir -p "$LOG_DIR"
if [ -n "${REUSE:-}" ] && [ ! -e "$WORK/questions.jsonl" ]; then
  cp "$REUSE"/questions.jsonl "$REUSE"/sample_meta.json "$REUSE"/answers_turbo_*.jsonl "$REUSE"/judgments_405b.meta.json "$WORK"/
  grep '"key": "turbo/' "$REUSE/judgments_405b.jsonl" > "$WORK/judgments_405b.jsonl"
  echo "reused $REUSE: $(wc -l < "$WORK/judgments_405b.jsonl") 405B-judge grades of 405B answers"
fi
PY=$VOICEAGENT_ENV/bin/python
LARGE=http://$NODE2:8100
TURBO=http://$NODE3:8200
TG="$PY -m voiceagent.analysis.tier_gap"

srun --overlap -N1 -n1 -w "$NODE2" --gpus-per-node=4 bash slurm/node2_llm.sh "$LOG_DIR" &
srun --overlap -N1 -n1 -w "$NODE3" --gpus-per-node=4 bash slurm/turbo_ray.sh head "$LOG_DIR" &
srun --overlap -N1 -n1 -w "$NODE4" --gpus-per-node=4 bash slurm/turbo_ray.sh worker "$LOG_DIR" &
$TG sample --work-dir "$WORK" --source "$DATA_DIR/distill/retrieved.jsonl" --n "${N:-400}"
"$PY" -m voiceagent.health --url "$LARGE" --timeout 1800
"$PY" -m voiceagent.health --url "$TURBO" --timeout 3000

# Answers: both models at once, each through both conditions.
( $TG answer --work-dir "$WORK" --tier large --rag on  --url "$LARGE" --model "$LLM_LARGE"
  $TG answer --work-dir "$WORK" --tier large --rag off --url "$LARGE" --model "$LLM_LARGE" ) &
A=$!
$TG answer --work-dir "$WORK" --tier turbo --rag on  --url "$TURBO" --model "$LLM_TURBO"
$TG answer --work-dir "$WORK" --tier turbo --rag off --url "$TURBO" --model "$LLM_TURBO"
wait $A

# Judges: each model grades all four answer sets.
$TG judge --work-dir "$WORK" --name 70b --url "$LARGE" --model "$LLM_LARGE" &
J=$!
$TG judge --work-dir "$WORK" --name 405b --url "$TURBO" --model "$LLM_TURBO"
wait $J
$TG report --work-dir "$WORK" | tee "$WORK/report.txt"
kill $(jobs -p) 2>/dev/null || true
