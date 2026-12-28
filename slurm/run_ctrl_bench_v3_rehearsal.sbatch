#!/bin/bash
#SBATCH --job-name pdc-v3-rehearsal
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G
#SBATCH --time 00:20:00
#SBATCH --array 0-11
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/v3-rehearsal-%A-%a.out

# CPU only, writes nothing but this log. Tasks 0-5: Qwen3-4B seeds 0-5; 6-11: Qwen3-8B seeds 0-5.
set -euo pipefail
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie NLTK_DATA=/home/hcao2/external/nltk_data
cd /home/hcao2/autoencoder_koopman_core
TAGS=(qwen3_4b qwen3_8b)
/scratch/hcao2/envs/sequor_vllm/bin/python scripts/ctrl_bench/rehearse_v3.py "${TAGS[$((SLURM_ARRAY_TASK_ID / 6))]}" $((SLURM_ARRAY_TASK_ID % 6))
