#!/bin/bash
#SBATCH --job-name pdc-re-control-diag
#SBATCH --cpus-per-task 16
#SBATCH --mem 40G
#SBATCH --time 01:00:00
#SBATCH --array 0-3
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/re-control-diag-%A_%a.out

# CPU ONLY. Teacher-forced check of the RE-Control value function of 22557254 on up to
# 88 unsteered eval replies. RUNTIME ~5-20 min per shard, a guess (depends on the node).
# Reads outputs/, writes /scratch/hcao2/re_control_diag/job_<id>/ only. NO pip install.
set -euo pipefail
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie OMP_NUM_THREADS=16
cd /home/hcao2/autoencoder_koopman_core
time python scripts/ctrl_bench/diagnose_re_control.py --agent-model Qwen/Qwen3-4B --tag qwen3_4b --seed 0 \
    --shard "$SLURM_ARRAY_TASK_ID" --shards 4 --out "/scratch/hcao2/re_control_diag/job_$SLURM_ARRAY_JOB_ID"
