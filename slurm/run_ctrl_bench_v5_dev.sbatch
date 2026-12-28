#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-v5dev
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 03:00:00
#SBATCH --array 0-5
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-v5dev-%A-%a.out

# PROTOCOL v5, DEVELOPMENT STAGE: docs/experiments/ctrl_bench_protocol_v5.md (gate written there first).
# Approved by the user 2026-12-28 (development stage only); submit from a clean commit.
# Tasks 0-2: Qwen3-4B seeds 0-2; 3-5: Qwen3-8B seeds 0-2.
#
# SCALE per task: excite on 100 fit prompts (500 generations), then six arms on 200 dev prompts, T = 5 with
# stopping at the first pass, cap 2048; at most 5,500 generations.
# RUNTIME 4B 30-50 min, 8B 50-90 min on an A100: v4 dev ran at most 3,900 generations in 19-20 min (22587292); replies are longer here.
# QUOTA: method (identification data and closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_v5_<TAG>_excite_s<SEED>/ and ctrl_bench_v5dev_<TAG>_<arm>_s<SEED>/;
#   run_v5.py refuses an existing directory.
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

time python scripts/ctrl_bench/run_v5.py --agent-model "$MODEL" --split dev --tag "$TAG" --seed "$SEED"
