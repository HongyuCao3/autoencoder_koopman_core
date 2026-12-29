#!/bin/bash
#SBATCH --job-name pdc-steer-a3
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 05:00:00
#SBATCH --array 0-5
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/steer-a3-%A-%a.out

# A3 of docs/experiments/koopman_theory_activation_plan.md: steer the copy switch on EVAL prompts (gate: section 5).
# Approved by the user 2026-12-28. Submit from a clean commit:
#   sbatch --dependency=afterok:<selection job id> slurm/run_steer_a3.sbatch
# Tasks 0-2: Qwen3-4B seeds 0-2; 3-5: Qwen3-8B seeds 0-2.
#
# SCALE per task: 100 prompts x 3 requests x 5 conditions = 1,500 generations, max_new_tokens 2048.
# RUNTIME 1.5-3 h per task on an A100; measured with double batches: selection 15 min (4B), over 24 min (8B).
# QUOTA: method (mechanism evidence).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_<TAG>_steer_s<SEED>/; an existing directory is refused.
# Then, on a CPU: scripts/ctrl_bench/analyze_steering.py --tag <TAG> --out results/koopman_theory/a3_<TAG>.json
# NO pip install.

set -euo pipefail
SEED=$((SLURM_ARRAY_TASK_ID % 3))
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then MODEL=Qwen/Qwen3-4B TAG=qwen3_4b; else MODEL=Qwen/Qwen3-8B TAG=qwen3_8b; fi
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/hcao2/autoencoder_koopman_core
nvidia-smi -L || true
time python scripts/ctrl_bench/steer_activations.py --stage eval --agent-model "$MODEL" --tag "$TAG" --seed "$SEED" --n-prompts 100
