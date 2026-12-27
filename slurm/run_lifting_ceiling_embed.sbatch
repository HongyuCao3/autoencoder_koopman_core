#!/bin/bash
#SBATCH --job-name pdc-lift-embed
#SBATCH --cpus-per-task 16
#SBATCH --mem 24G
#SBATCH --time 01:30:00
#SBATCH --array 0-7
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/lift-embed-%A_%a.out
# CPU ONLY. Reply embeddings for scripts/probe_lifting_ceiling.py (exploratory). NO pip install.
set -euo pipefail
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=16
cd /home/hcao2/autoencoder_koopman_core
time /scratch/hcao2/envs/sequor_vllm/bin/python scripts/probe_lifting_ceiling.py embed \
    --store "/scratch/hcao2/lifting_ceiling/job_$SLURM_ARRAY_JOB_ID" --shard "$SLURM_ARRAY_TASK_ID" --shards 8
