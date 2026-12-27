#!/bin/bash
#SBATCH --job-name pdc-e7b-synthetic
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G
#SBATCH --time 00:40:00
#SBATCH --array 0-3
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/e7b-synthetic-%A_%a.out

# CPU ONLY. E7(b), tmlr_identifiability_robustness_plan.md section 5. ~4 min per level
# (13 s per seed, smoke run). Writes results/synthetic_positive_control/. NO pip install.
set -euo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
cd /home/hcao2/autoencoder_koopman_core
LEVELS=("--measured" "--persistence 0.3" "--persistence 0.6" "--persistence 0.8")
time /scratch/hcao2/envs/sequor_vllm/bin/python scripts/synthetic_positive_control.py ${LEVELS[$SLURM_ARRAY_TASK_ID]}
