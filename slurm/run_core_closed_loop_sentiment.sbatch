#!/bin/bash
#SBATCH --job-name pdc-core-closed-loop-sentiment
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 1:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/core-closed-loop-sentiment-%j.out

# E3b ON sentiment_t5 -- submission approved by the user on 2026-12-26. E3a passed
# (22555360), so the spec adds this task: docs/experiments/tmlr_identifiability_robustness_plan.md
# section 2. Same four arms as 22555361. Only 10 test prompts: wide intervals.
#
# SCALE 3 seeds x 4 arms x 10 test prompts x 5 turns = 600 generations, cap 96.
# RUNTIME ~5 min: three engine starts dominate (22555361: 5,040 generations + 3 starts in 5m11).
# QUOTA: method (closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/core_closed_loop_sentiment_<arm>_s<seed>/,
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

for SEED in 0 1 2; do
  python scripts/run_core_closed_loop.py --task sentiment_t5 --agent-model Qwen/Qwen3-4B --seed "$SEED"
done
