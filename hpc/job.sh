#!/bin/bash
#SBATCH --job-name=fresh
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
# Choose the partition or GPU type of your cluster, e.g. #SBATCH --partition=... or --gres=gpu:a30:1
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
nvidia-smi --query-gpu=name,driver_version --format=csv
# stop 20 minutes before the limit: 23 h 40 min
julia -t "${SLURM_CPUS_PER_TASK:-4}" --project main_gpu.jl "$@" walltime=85200
