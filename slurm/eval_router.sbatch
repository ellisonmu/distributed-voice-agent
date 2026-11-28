#!/usr/bin/env bash
# Routing accuracy (Task 4): serve the 8B on one GPU with both router adapters and score the base
# model and each adapter on the held-out router set.
#   sbatch -A "$NERSC_ACCOUNT" slurm/eval_router.sbatch
# Writes $OUT/<name>.jsonl per model (base plus each adapter) and $OUT/report.json. Other adapters:
#   LORAS="router_dec=$SCRATCH/router-fsdp-decision/adapter" sbatch -A "$NERSC_ACCOUNT" slurm/eval_router.sbatch
#SBATCH -J voiceagent-router-eval
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 00:30:00
#SBATCH -o logs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source slurm/job_env.sh
PY=$VOICEAGENT_ENV/bin/python
DATA=${DATA:-$DATA_DIR/distill/val.jsonl}
OUT=${OUT:-logs/router-eval-$SLURM_JOB_ID}
mkdir -p "$OUT"
URL=http://$(hostname):8001
LORAS=${LORAS:-"router_ddp=$SCRATCH/router-ddp/adapter router_fsdp=$SCRATCH/router-fsdp/adapter"}
read -r -a LORA_LIST <<<"$LORAS"
NAMES=(base)
for x in "${LORA_LIST[@]}"; do NAMES+=("${x%%=*}"); done

CUDA_VISIBLE_DEVICES=0 "$VLLM_ENV/bin/vllm" serve "$LLM_SMALL" --port 8001 --max-model-len 8192 \
  --enable-lora --max-lora-rank 16 --max-loras "${#LORA_LIST[@]}" --lora-modules "${LORA_LIST[@]}" \
  >"$OUT/vllm.log" 2>&1 &
"$PY" -m voiceagent.health --url "$URL" --timeout 1200

for NAME in "${NAMES[@]}"; do
  MODEL=$([ "$NAME" = base ] && echo "$LLM_SMALL" || echo "$NAME")
  "$PY" -m training.eval_router run --url "$URL" --model "$MODEL" --data "$DATA" --out "$OUT/$NAME.jsonl"
done
REPORTS=()
for NAME in "${NAMES[@]}"; do REPORTS+=("$OUT/$NAME.jsonl"); done
"$PY" -m training.eval_router report "${REPORTS[@]}" --out "$OUT/report.json"
kill $(jobs -p) 2>/dev/null || true
