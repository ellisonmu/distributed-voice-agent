#!/usr/bin/env bash
# E7 body of run_32gpu.sbatch: two independent copies of the 16-GPU stack on 8 nodes.
#   replica A = nodes 1-4 (configs/cluster_32gpu_a.yaml), replica B = nodes 5-8 (cluster_32gpu_b.yaml).
# Per replica this is what sweep.sh does for 4 nodes: services on node 1, 70B on node 2, Ray head on
# node 3 and worker on node 4 (405B, TP=4 x PP=2). N is the TOTAL number of callers: each replica runs
# N/2 callers on its own half of the questions, at the same time, so N must be even.
set -euo pipefail
source slurm/env.sh
source slurm/job_env.sh

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[ "${#NODES[@]}" -eq 8 ] || { echo "E7 needs exactly 8 nodes, got ${#NODES[@]}" >&2; exit 1; }
[ -x "$VLLM_ENV/bin/ray" ] || { echo "Ray is not installed: $VLLM_ENV/bin/pip install ray" >&2; exit 1; }
# Every node name, so each replica's config can expand ${NODE1}..${NODE8}.
for i in 1 2 3 4 5 6 7 8; do export "NODE$i=${NODES[$((i-1))]}"; done

RUN_DIR=logs/run-$SLURM_JOB_ID
mkdir -p "$RUN_DIR/A" "$RUN_DIR/B"          # service logs per replica; load logs go flat in $RUN_DIR
SWEEP_N=${SWEEP_N:-"2 8 16 32 64 128"}
SWEEP_POLICIES=${SWEEP_POLICIES:-"adaptive"}
DURATION=${DURATION:-180}
WARMUP=${WARMUP:-30}
START_DELAY=${START_DELAY:-45}              # seconds between launching the two loadgens and their shared t0
PY=$VOICEAGENT_ENV/bin/python

# launch_replica DIR N1 N2 N3 N4: the four srun steps of sweep.sh for one 4-node replica. NODE1-4 are
# overridden for the step, so the unseen node scripts see their own replica's nodes, as in a 16-GPU job.
launch_replica() {
  local dir=$1 n1=$2 n2=$3 n3=$4 n4=$5
  NODE1=$n1 NODE2=$n2 NODE3=$n3 NODE4=$n4 srun --overlap -N1 -n1 -w "$n1" --gpus-per-node=4 bash slurm/node1_services.sh "$dir" &
  NODE1=$n1 NODE2=$n2 NODE3=$n3 NODE4=$n4 srun --overlap -N1 -n1 -w "$n2" --gpus-per-node=4 bash slurm/node2_llm.sh "$dir" &
  NODE1=$n1 NODE2=$n2 NODE3=$n3 NODE4=$n4 TURBO_HEAD=$n3 srun --overlap -N1 -n1 -w "$n3" --gpus-per-node=4 bash slurm/turbo_ray.sh head "$dir" &
  NODE1=$n1 NODE2=$n2 NODE3=$n3 NODE4=$n4 TURBO_HEAD=$n3 srun --overlap -N1 -n1 -w "$n4" --gpus-per-node=4 bash slurm/turbo_ray.sh worker "$dir" &
}
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
launch_replica "$RUN_DIR/A" "$NODE1" "$NODE2" "$NODE3" "$NODE4"
launch_replica "$RUN_DIR/B" "$NODE5" "$NODE6" "$NODE7" "$NODE8"
echo "A=${NODES[*]:0:4} B=${NODES[*]:4:4} run_dir=$RUN_DIR"

# Load starts only when BOTH replicas are healthy; either failing stops the job.
"$PY" -m voiceagent.health --config configs/cluster_32gpu_a.yaml --timeout 2400 &
ha=$!
"$PY" -m voiceagent.health --config configs/cluster_32gpu_b.yaml --timeout 2400 &
hb=$!
wait "$ha"
wait "$hb"

for policy in $SWEEP_POLICIES; do
  for n in $SWEEP_N; do
    if [ $((n % 2)) -ne 0 ] || [ "$n" -lt 2 ]; then
      echo "skipping N=$n: E7 splits callers evenly, so N must be even and >= 2" >&2; continue
    fi
    start_at=$(( $(date +%s) + START_DELAY ))   # one shared t0, so both warm-up windows line up
    pids=()
    for r in 0 1; do
      cfg=configs/cluster_32gpu_$([ "$r" = 0 ] && echo a || echo b).yaml
      # _r0 / _r1 in the file name makes each replica's run_id unique: the judge keys turns by
      # run_id/caller_id/turn_idx, and both replicas have callers 0..N/2-1.
      "$PY" -m voiceagent.loadgen --config "$cfg" --eval "$DATA_DIR/eval/eval.jsonl" \
        --n $((n / 2)) --n-total "$n" --shard "$r/2" --policy "$policy" \
        --duration "$DURATION" --warmup "$WARMUP" --start-at "$start_at" \
        --out "$RUN_DIR/${policy}_n${n}_r${r}.jsonl" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  done
done

"$PY" -m voiceagent.analysis.summarize "$RUN_DIR"/*_n*.jsonl --merge-replicas \
  --out "$RUN_DIR/summary.csv" --asr-out "$RUN_DIR/asr_by_snr.csv"
kill $(jobs -p) 2>/dev/null || true