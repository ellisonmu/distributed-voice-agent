#!/usr/bin/env bash
# E7: 32 GPUs = two parallel copies of the 4-node stack, each serving half of the jobs. Submit from the repo root:
#   SWEEP_N="2 16 64 128" DURATION=120 sbatch -A "$NERSC_ACCOUNT" slurm/run_32gpu.sbatch
# N is the TOTAL number of callers (even). An 8-node hour costs 32 GPU-hours, so start small.
#SBATCH -J voiceagent-32gpu
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 02:30:00
#SBATCH -o logs/slurm-%j.out
cd "$SLURM_SUBMIT_DIR"
exec bash slurm/sweep_32gpu.sh
