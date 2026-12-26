#!/bin/bash
#SBATCH --job-name pdc-core-closed-loop
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 1:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/core-closed-loop-%j.out

# E3b CLOSED LOOP ON sentence_length_t10 -- submission approved by the user on
# 2026-12-26; it needs the output of run_core_excite_sampled.sbatch first.
# Spec: docs/experiments/tmlr_identifiability_robustness_plan.md section 2 (E3b).
# sentiment_t5 joins only if E3a passes (then: TASKS="sentence_length_t10 sentiment_t5").
#
# SCALE 3 seeds x 4 arms x 42 test prompts x 10 turns = 5,040 generations, cap 256.
# RUNTIME 6-15 min, scaled from 19443006 (7,560 generations + 3 starts in 6m11).
# QUOTA: method (closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/core_closed_loop_<task>_<arm>_s<seed>/,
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

TASKS="sentence_length_t10"
for TASK in $TASKS; do
  for SEED in 0 1 2; do
    python scripts/run_core_closed_loop.py --task "$TASK" --agent-model Qwen/Qwen3-4B --seed "$SEED"
  done
done
