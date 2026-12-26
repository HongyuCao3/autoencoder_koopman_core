#!/bin/bash
#SBATCH --job-name pdc-core-arms-qwen-nothink
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 1:30:00
#SBATCH --requeue
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/core-arms-qwen-nothink-%j.out

# E4 QWEN CONTROL HALF OF THE BACKBONE PAIR -- submission approved by the
# user on 2026-12-26. Spec: docs/experiments/tmlr_identifiability_robustness_plan.md
# section 3; pair design: docs/experiments/second_backbone_plan_2026-09-17.md.
#
# WHY. 16035914 collected this arm with thinking on: 90.6% of sentence_length_t10
# rows and 100% of character_length_t5 rows hit the cap, and words were counted
# inside <think>. The gemma half (16035913) is valid but has no valid control.
# Same command lines as 16035914 plus --disable-thinking and new output paths.
#
# even_odd_t5 RUNS LAST: its wrong-answer feedback branch has no landed witness
# and raises, and under `set -e` that would stop any task after it.
#
# SCALE 7,740 generations (2,520 + 1,800 + 420 + 2,880 + 120), greedy.
# RUNTIME 10-20 min. ASSUMPTIONS: 16035914 took 16m21 with thinking on; replies
# are shorter with it off, and five engine starts (~1.5 min each) are the floor.
#
# ENV: sequor_vllm rebuilt and Qwen3-4B re-downloaded on 2026-12-26.
#
# QUOTA: method. ARTIFACTS: outputs/core_qwen3_4b_nothink_<task>/, none exists.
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

for TASK in sentence_length_t10 character_length_t5 average_word_length_t5 vector_count_stage1_t10 even_odd_t5; do
  echo "=== $TASK (qwen3_4b, thinking off) ==="
  python scripts/run_core_collection_arm.py \
    --task "$TASK" \
    --agent-model Qwen/Qwen3-4B \
    --disable-thinking \
    --out-dir persona_drift_control/outputs/core_qwen3_4b_nothink_$TASK
done
