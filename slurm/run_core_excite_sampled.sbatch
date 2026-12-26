#!/bin/bash
#SBATCH --job-name pdc-core-excite-sampled
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 2:00:00
#SBATCH --requeue
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/core-excite-sampled-%j.out

# E3a SENTIMENT EXCITATION + E3b IDENTIFICATION DATA -- submission approved
# by the user on 2026-12-26. Spec: docs/experiments/tmlr_identifiability_robustness_plan.md
# section 2. Rulings 2026-12-26: sampling at T=0.7 / top_p=0.8 / top_k=20 with
# thinking off; sentence_length_t10 re-collected under the same sampling (the
# greedy 4b data of 19443006 stay as they are); sentiment feedback carries no
# direction sentence. Turn-1 prompts are the landed ones verbatim. From turn 2 on
# the command is random: [5, 100] words, or one of the five landed sentiment levels.
#
# SCALE 3 seeds x (252 x 10 + 60 x 5) = 8,460 generations, caps 256 / 96 tokens.
# RUNTIME 10-30 min. ASSUMPTIONS: 19443006 took 6m11 for 7,560 generations and
# three engine starts; this job has six starts (~1.5 min each) and Cardiff RoBERTa
# scoring of 900 sentences on CPU.
#
# QUOTA: method (identification data).
# ARTIFACTS persona_drift_control/outputs/core_excite_sampled_{sentence_length,sentiment}_<seed>/,
# none exists; the runner refuses an existing trajectories.jsonl.
# NO pip install. Uses vLLM: do not run beside another vLLM job.

set -euo pipefail

module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm

export HF_HOME=/scratch/hcao2/hf_cache
export PYTHONNOUSERSITE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0

cd /home/hcao2/autoencoder_koopman_core

nvidia-smi -L || true

for TASK in sentence_length_t10 sentiment_t5; do
  for SEED in 0 1 2; do
    echo "=== $TASK command + sampling seed $SEED ==="
    python scripts/run_core_collection_arm.py \
      --task "$TASK" \
      --agent-model Qwen/Qwen3-4B \
      --command-policy random \
      --command-seed "$SEED" \
      --decoding sample \
      --sampling-seed "$SEED" \
      --disable-thinking \
      --out-dir "persona_drift_control/outputs/core_excite_sampled_${TASK%_t*}_$SEED"
  done
done
