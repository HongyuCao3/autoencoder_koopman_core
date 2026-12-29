#!/bin/bash
#SBATCH --job-name pdc-ctrl-wording
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 02:00:00
#SBATCH --array 0-5
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-wording-%A-%a.out

# WORDING ABLATION: docs/experiments/wording_ablation_plan.md (readings signed by the user 2026-12-29, before any run).
# Submission approved by the user 2026-12-29. Submit from a clean commit.
# Tasks 0-2: Qwen3-4B seeds 0-2; 3-5: Qwen3-8B seeds 0-2.
#
# SCALE per task: 194-214 stored conversations x 9 messages = 1,746-1,926 generations of one reply, cap 2048.
# RUNTIME 4B 10-20 min, 8B 15-30 min on an A100 (v4 dev: at most 3,900 generations in 19-20 min, 22587292; 8B not measured).
# QUOTA: method (ablation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_v3_<TAG>_wording_s<SEED>/; an existing directory is refused.
# Then, on a CPU: scripts/ctrl_bench/analyze_wording.py --tag <TAG> --out results/ctrl_bench_wording/<TAG>.json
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

time python scripts/ctrl_bench/run_wording.py --agent-model "$MODEL" --tag "$TAG" --seed "$SEED"
