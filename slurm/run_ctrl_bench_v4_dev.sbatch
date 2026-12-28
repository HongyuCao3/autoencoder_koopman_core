#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-v4dev
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 02:00:00
#SBATCH --array 0-2
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-v4dev-%A-%a.out

# PROTOCOL v4, DEVELOPMENT STAGE: docs/experiments/ctrl_bench_protocol_v4.md (gate written there first).
# Approved by the user 2026-12-28. One sampling seed per array task, Qwen3-4B.
#
# SCALE per task: excite on 150 fit prompts (750 generations), then five arms on 150 dev prompts,
# T = 5 with stopping when both counts are admissible, cap 2048; at most 3,900 generations.
# RUNTIME 15-25 min on an A100 (v3 dev: about 2,600 generations in 13-15 min, 22581044).
# QUOTA: method (identification data and closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_v4_qwen3_4b_excite_s<SEED>/ and
#   ctrl_bench_v4dev_qwen3_4b_<arm>_s<SEED>/; run_v4.py refuses an existing directory.
# NO pip install; compile caches are per job (15943452).

set -euo pipefail
SEED=$SLURM_ARRAY_TASK_ID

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

time python scripts/ctrl_bench/run_v4.py --agent-model Qwen/Qwen3-4B --split dev --tag qwen3_4b --seed "$SEED" \
    --arms excite fixed_target dither kompas2 decoupled joint
