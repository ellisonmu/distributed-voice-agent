#!/usr/bin/env bash
# Reruns the router and every load experiment with Llama 3.1 70B as the middle tier, the same
# generation as the 405B (E8 found Llama 3.3 70B matches the 405B, Llama 3.1 70B does not).
# Run from the repo root on a login node:   bash slurm/rerun_llama31.sh
#
# Nothing from the Llama 3.3 runs is overwritten. New outputs:
#   router set   $DATA_DIR/distill-llama31 (retrieved passages and 8B answers copied from distill/)
#   router       $SCRATCH/router-fsdp-decision-llama31
#   runs         logs/run-<job>; every job ID is appended to logs/rerun-llama31-jobs.txt
#
# Chain: distill (70B answers) -> label (405B judge) -> train (FSDP, loss on the decision token)
#   -> router eval, E4, E2, E5 x3, E6 -> 405B judge of every run.
# The E3 base-router run needs no adapter and starts at once. E3's decision-loss row is E4's adaptive
# policy, which now has the same setup (decision-loss router, bank filler). E1's always_* runs are
# repeated inside E4. E5 at TP=8 failed before serving any 70B traffic and is not rerun.
set -euo pipefail
source slurm/env.sh
export LARGE_MODEL=${LARGE_MODEL:-hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4}
D=$DATA_DIR/distill-llama31
R=$SCRATCH/router-fsdp-decision-llama31
LOG=${LOG:-logs/rerun-llama31-jobs.txt}
SB=(sbatch --parsable -A "$NERSC_ACCOUNT")
mkdir -p "$D" logs
cp -n "$DATA_DIR/distill/retrieved.jsonl" "$DATA_DIR/distill/answers_small.jsonl" "$D/"
echo "# $(date) LARGE_MODEL=$LARGE_MODEL" >>"$LOG"
note() { echo "$1=$2" | tee -a "$LOG"; }

# Router (tasks 3 and 4).
d=$(WORK=$D "${SB[@]}" -t 01:00:00 slurm/distill.sbatch); note distill "$d"
l=$(WORK=$D "${SB[@]}" -d "afterok:$d" slurm/distill_label_405b.sbatch); note label "$l"
t=$(WORK=$D STRATEGY=fsdp OUT=$R TRAIN_ARGS="--loss-on decision" "${SB[@]}" -t 00:45:00 -d "afterok:$l" \
  slurm/train.sbatch); note train "$t"
note router_eval "$(DATA=$D/val.jsonl LORAS="router_dec=$R/adapter" "${SB[@]}" -d "afterok:$t" slurm/eval_router.sbatch)"

# E3 base router: the 8B prompted alone, so no adapter to wait for.
e3=$(env -u ROUTER_LORA LLM_ROUTER="$LLM_SMALL" SWEEP_POLICIES=adaptive SWEEP_N="8 32 64" DURATION=120 \
  "${SB[@]}" -t 00:50:00 slurm/run_16gpu.sbatch); note e3_base "$e3"

# Everything else serves the new adapter.
export ROUTER_LORA=$R/adapter LLM_ROUTER=router DURATION=120
after=(-d "afterok:$t")
e4=$(SWEEP_N="1 8 32 64" "${SB[@]}" -t 01:45:00 "${after[@]}" slurm/run_16gpu.sbatch); note e4 "$e4"
e2=$(RAG_KIND=none SWEEP_POLICIES=adaptive SWEEP_N="8 32 64" "${SB[@]}" -t 00:50:00 "${after[@]}" \
  slurm/run_16gpu.sbatch); note e2_rag_off "$e2"
e5a=$(LARGE_TP=2 SWEEP_POLICIES=adaptive SWEEP_N="1 32" "${SB[@]}" -t 00:45:00 "${after[@]}" \
  slurm/run_16gpu.sbatch); note e5_70b_tp2 "$e5a"
e5b=$(TURBO_TP=2 TURBO_PP=4 SWEEP_POLICIES=adaptive SWEEP_N="1 32" "${SB[@]}" -t 00:45:00 "${after[@]}" \
  slurm/run_16gpu.sbatch); note e5_405b_tp2pp4 "$e5b"
e5c=$(CONFIG=configs/cluster_16gpu_1small.yaml SWEEP_POLICIES=adaptive SWEEP_N="1 32" "${SB[@]}" -t 00:45:00 \
  "${after[@]}" slurm/run_16gpu.sbatch); note e5_one_small "$e5c"
e6=$(SWEEP_POLICIES=adaptive SWEEP_N="1 8 32 64" "${SB[@]}" -t 00:45:00 "${after[@]}" slurm/run_8gpu.sbatch)
note e6_8gpu "$e6"

# Grade every run that produced turns, once all have ended (a failed run is skipped, not fatal).
RUNS=""
for j in $e3 $e4 $e2 $e5a $e5b $e5c $e6; do RUNS+=" logs/run-$j"; done
note judge "$(RUNS="${RUNS# }" "${SB[@]}" -t 02:30:00 -d "afterany:$e3:$e4:$e2:$e5a:$e5b:$e5c:$e6" \
  slurm/judge_405b.sbatch)"
