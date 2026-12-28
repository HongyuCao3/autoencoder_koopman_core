#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-v3
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 05:00:00
#SBATCH --array 0-5
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-v3-%A-%a.out

# PROTOCOL v3, CONFIRMATION: docs/experiments/ctrl_bench_protocol_v3.md section 6 (readings signed there first).
# Approved by the user 2026-12-27. Tasks 0-2: Qwen3-4B seeds 0-2; 3-5: Qwen3-8B seeds 0-2.
#
# SCALE per task: 651 eval prompts, then 497 new COLLIE prompts; six arms, T = 5 with stopping at the first
# admissible reading, cap 2048. At most 28,700 generations; roughly 9,000 expected.
# RUNTIME 4B 40-60 min, 8B 1-2 h on an A100: scaled from 22581044 (322 prompts, about 2,600 generations,
# 13-15 min on 4B); 8B has not been timed on v3.
# QUOTA: method (closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_{v3,v3collie}_<TAG>_<arm>_s<SEED>/; run_v3.py refuses an existing directory.
# NO pip install; compile caches are per job (15943452).

set -euo pipefail
SEED=$((SLURM_ARRAY_TASK_ID % 3))
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then MODEL=Qwen/Qwen3-4B TAG=qwen3_4b; else MODEL=Qwen/Qwen3-8B TAG=qwen3_8b; fi

module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm

export HF_HOME=/scratch/hcao2/hf_cache
export HF_HUB_OFFLINE=1
export NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/hcao2/external/Collie
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT=/scratch/hcao2/vllm_cache/job_${SLURM_JOB_ID:-local}
export TORCHINDUCTOR_CACHE_DIR=/scratch/hcao2/inductor_cache/job_${SLURM_JOB_ID:-local}
export TRITON_CACHE_DIR=/scratch/hcao2/triton_cache/job_${SLURM_JOB_ID:-local}
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

cd /home/hcao2/autoencoder_koopman_core

nvidia-smi -L || true

time python scripts/ctrl_bench/run_v3.py --stage confirm --agent-model "$MODEL" --excite-tag "$TAG" --tag "v3_$TAG" --seed "$SEED"
time python scripts/ctrl_bench/run_v3.py --stage confirm --agent-model "$MODEL" --excite-tag "$TAG" --tag "v3collie_$TAG" --seed "$SEED" \
    --items datasets/ctrl_bench/v3_collie_new/items.jsonl
