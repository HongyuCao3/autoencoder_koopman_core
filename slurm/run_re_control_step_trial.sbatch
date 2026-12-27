#!/bin/bash
#SBATCH --job-name pdc-re-control-steps
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 03:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/re-control-steps-%j.out

# RE-Control step-size trial, Qwen3-4B seed 0. Approved by the user 2026-12-27.
# Rule: docs/experiments/ctrl_bench_protocol_v2.md section 5, written before the run.
# SCALE 80 validation prompts x 4 samples x 4 step sizes = 1,280 replies, cap 2048.
# RUNTIME 25-60 min, extrapolated from 22557254 (~2,900 replies plus value training
# in 117 min at batch 32; batch 64 here). QUOTA: instrument.
# ARTIFACT outputs/ctrl_bench_qwen3_4b_re_control_step_trial_s0/. Transformers, no vLLM,
# no pip install.
set -euo pipefail
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
cd /home/hcao2/autoencoder_koopman_core
nvidia-smi -L || true
time python scripts/ctrl_bench/tune_re_control_steps.py --agent-model Qwen/Qwen3-4B --tag qwen3_4b --seed 0
