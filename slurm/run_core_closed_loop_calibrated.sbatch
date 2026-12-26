#!/bin/bash
#SBATCH --job-name pdc-core-closed-loop-calibrated
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 1:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/core-closed-loop-calibrated-%j.out

# E3b CALIBRATED FIXED SCHEDULE -- an arm outside the spec, approved by the user on
# 2026-12-26. One command per prompt, set by the model fitted on the excitation data
# and held over all turns, so no reading moves it. greedy_h1 minus calibrated is what
# feedback adds. Same prompts, seeds and per-request sampling seeds as the other arms.
#
# SCALE 3 seeds x (42 x 10 + 10 x 5) = 1,410 generations, caps 256 / 96.
# RUNTIME 5-10 min: six engine starts (~1.2 min each) dominate.
# QUOTA: method (closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/core_closed_loop_{sentence_length,sentiment}_calibrated_s<seed>/,
# none exists; the runner refuses an existing directory.
# NO pip install. Uses vLLM: do not run beside another vLLM job.

set -euo pipefail

module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm

export HF_HOME=/scratch/hcao2/hf_cache
export PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0

cd /home/hcao2/autoencoder_koopman_core

for TASK in sentence_length_t10 sentiment_t5; do
  for SEED in 0 1 2; do
    python scripts/run_core_closed_loop.py --task "$TASK" --agent-model Qwen/Qwen3-4B --seed "$SEED" --arms calibrated
  done
done
