#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-vllm
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 08:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-vllm-%x-%j.out

# E1 + E2, THE NINE vLLM ARMS (no RE-Control), ONE (MODEL, SEED) PER JOB. Protocol v2.1:
# docs/experiments/ctrl_bench_protocol_v2.md; readings D-C1 to D-C4 are signed there
# and in ctrl_bench_rerun_plan.md section 6. Same commands as run_ctrl_bench_full.sbatch
# minus re_control.py, which is on hold until its steering strength is understood.
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-4B,TAG=qwen3_4b,SEED=1 slurm/run_ctrl_bench_vllm_arms.sbatch
# Approved (user, 2026-12-27): Qwen3-4B seeds 1 2, Qwen3-8B seeds 0 1 2.
#
# SCALE per job: 322 fit / 651 eval prompts, nine arms, T = 5, cap 2048, 34,160 generations.
# RUNTIME Qwen3-4B 1.4 h (measured, 22557254, 81 min on an A100). Qwen3-8B 2-3 h, a guess:
# about twice the weights, never timed on this benchmark.
# QUOTA: method (excite: identification; the rest: closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_<TAG>_<arm>_s<SEED>/; run.py refuses
# an existing directory. Arms are written one by one as they finish.
# NO pip install. Jobs may run side by side: every compile cache is per job, the fix for the
# shared-cache crash of 15943452 (docs/LEDGER.md, 2026-09-14). Do not drop those exports.

set -euo pipefail
: "${MODEL:?}" "${TAG:?}" "${SEED:?}"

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

time python scripts/ctrl_bench/run.py --agent-model "$MODEL" --tag "$TAG" --seed "$SEED"
python scripts/ctrl_bench/pilot_check.py --tag "$TAG" --seed "$SEED" \
    --arms base excite fixed_target random calibrated greedy_h1 kompas tmpc tmpc5
