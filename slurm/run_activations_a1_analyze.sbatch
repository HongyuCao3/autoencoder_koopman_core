#!/bin/bash
#SBATCH --job-name pdc-activations-a1-fit
#SBATCH --cpus-per-task 16
#SBATCH --mem 48G
#SBATCH --time 02:00:00
#SBATCH --array 0-1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/activations-a1-fit-%A-%a.out

# CPU ONLY. Probes and gate of A1; needs all three seeds of the model from run_activations_a1.sbatch:
#   sbatch --dependency=afterok:<extraction job id> slurm/run_activations_a1_analyze.sbatch
# Writes results/koopman_theory/a1_<TAG>.json; an existing file is refused. NO pip install.
set -euo pipefail
TAGS=(qwen3_4b qwen3_8b); TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export NLTK_DATA=/home/hcao2/external/nltk_data PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd /home/hcao2/autoencoder_koopman_core
time python scripts/ctrl_bench/analyze_activations.py --root /scratch/hcao2/ctrl_bench_activations --tag "$TAG" \
    --out "results/koopman_theory/a1_$TAG.json"
