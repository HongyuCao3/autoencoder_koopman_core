#!/bin/bash
#SBATCH --job-name pdc-steer-a3-select
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 05:00:00
#SBATCH --array 0-1
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/steer-a3-select-%A-%a.out

# A3 of docs/experiments/koopman_theory_activation_plan.md, section 8: choose position and strength on FIT prompts.
# Approved by the user 2026-12-28. Submit from a clean commit, then run_steer_a3.sbatch with afterok on this job.
# Task 0: Qwen3-4B; 1: Qwen3-8B.
#
# SCALE per task: 40 prompts x 3 requests x 9 settings = 1,080 generations; 960 more only if pushing the last prompt
#   token moves the copy rate by less than 0.10. max_new_tokens 2048, HF generation with batches of 8 to 28.
# RUNTIME 1-3 h per task on an A100; measured with double batches: selection 15 min (4B), over 24 min (8B). The log prints the time after every batch.
# QUOTA: method (mechanism evidence).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_<TAG>_steer_select_s0/; an existing directory is refused.
# Reads the activations of job 22594814 on scratch. NO pip install.

set -euo pipefail
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then MODEL=Qwen/Qwen3-4B TAG=qwen3_4b; else MODEL=Qwen/Qwen3-8B TAG=qwen3_8b; fi
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/hcao2/autoencoder_koopman_core
nvidia-smi -L || true
time python scripts/ctrl_bench/steer_activations.py --stage select --agent-model "$MODEL" --tag "$TAG" --n-prompts 40
