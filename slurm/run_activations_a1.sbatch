#!/bin/bash
#SBATCH --job-name pdc-activations-a1
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 01:30:00
#SBATCH --array 0-5
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/activations-a1-%A-%a.out

# A1 of docs/experiments/koopman_theory_activation_plan.md: states before the reply (gate written there first).
# Approved by the user 2026-12-28. Submit from a clean commit, then run_activations_a1_analyze.sbatch.
# Tasks 0-2: Qwen3-4B seeds 0-2; 3-5: Qwen3-8B seeds 0-2.
#
# SCALE per task: 3,292 forward passes on stored conversations (4.2-4.3 M tokens, longest about 11.6 k), no generation.
# RUNTIME 5-20 min per task on an A100, a guess: not measured. The log prints the time after 100 and 1,000 passes.
# QUOTA: method (mechanism evidence).
# ARTIFACTS /scratch/hcao2/ctrl_bench_activations/activations_<TAG>_s<SEED>/ (1.2 GB for 4B, 1.9 GB for 8B, each);
#   an existing directory is refused. Nothing under outputs/. Scratch is purged: analyse soon after.
# NO pip install.

set -euo pipefail
SEED=$((SLURM_ARRAY_TASK_ID % 3))
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then MODEL=Qwen/Qwen3-4B TAG=qwen3_4b; else MODEL=Qwen/Qwen3-8B TAG=qwen3_8b; fi
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
cd /home/hcao2/autoencoder_koopman_core
nvidia-smi -L || true
time python scripts/ctrl_bench/extract_activations.py --agent-model "$MODEL" --tag "$TAG" --seed "$SEED" \
    --out-root /scratch/hcao2/ctrl_bench_activations
