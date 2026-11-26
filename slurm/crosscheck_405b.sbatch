#!/usr/bin/env bash
# Second-judge check of the router labels: serve the 405B on 2 nodes (as in turbo_2node.sbatch) and
# have it regrade N random labelled questions with the 70B judge's rubric. See training/crosscheck_labels.py.
#   WORK=$DATA_DIR/distill sbatch -A "$NERSC_ACCOUNT" slurm/crosscheck_405b.sbatch
# Writes $WORK/crosscheck.jsonl, $WORK/crosscheck_meta.json and $WORK/crosscheck_report.txt.
# Resumable: submit again and it skips questions already regraded.
#SBATCH -J voiceagent-crosscheck
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 01:00:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
: "${WORK:?set WORK to a distill directory, e.g. WORK=\$DATA_DIR/distill}"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export NODE3=${NODES[0]} NODE4=${NODES[1]}
RUN_DIR=logs/crosscheck-$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
PY=$VOICEAGENT_ENV/bin/python
URL=http://$NODE3:8200

srun --overlap -N1 -n1 -w "$NODE3" --gpus-per-node=4 bash slurm/turbo_ray.sh head "$RUN_DIR" &
srun --overlap -N1 -n1 -w "$NODE4" --gpus-per-node=4 bash slurm/turbo_ray.sh worker "$RUN_DIR" &
"$PY" -m voiceagent.health --url "$URL" --timeout 3000
"$PY" -m training.crosscheck_labels run --work-dir "$WORK" --url "$URL" --model "$LLM_TURBO" --n "${N:-100}"
"$PY" -m training.crosscheck_labels report --work-dir "$WORK" | tee "$WORK/crosscheck_report.txt"
kill $(jobs -p) 2>/dev/null || true
