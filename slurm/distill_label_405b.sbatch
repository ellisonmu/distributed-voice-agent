#!/usr/bin/env bash
# Labels the router set with the 405B as judge, after slurm/distill.sbatch has written both tiers'
# answers. The 405B runs on 2 nodes as in turbo_2node.sbatch; it judges the 8B's and the 70B's
# answers, writes the filler lines, then assemble writes train.jsonl / val.jsonl.
#   sbatch -A "$NERSC_ACCOUNT" --dependency=afterok:<distill job> slurm/distill_label_405b.sbatch
# Resumable: submit again and it skips questions already labelled. The judge's exact model,
# revision and prompt hash are in $DATA_DIR/distill/label_meta.json.
#SBATCH -J voiceagent-label405
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
WORK=${WORK:-$DATA_DIR/distill}
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export NODE3=${NODES[0]} NODE4=${NODES[1]}
RUN_DIR=logs/label405-$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
PY=$VOICEAGENT_ENV/bin/python
URL=http://$NODE3:8200

srun --overlap -N1 -n1 -w "$NODE3" --gpus-per-node=4 bash slurm/turbo_ray.sh head "$RUN_DIR" &
srun --overlap -N1 -n1 -w "$NODE4" --gpus-per-node=4 bash slurm/turbo_ray.sh worker "$RUN_DIR" &
"$PY" -m voiceagent.health --url "$URL" --timeout 3000
"$PY" training/build_distill_set.py label --work-dir "$WORK" --url "$URL" --model "$LLM_TURBO"
"$PY" training/build_distill_set.py assemble --work-dir "$WORK"
kill $(jobs -p) 2>/dev/null || true
