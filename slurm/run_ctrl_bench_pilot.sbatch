#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-pilot
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 2:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-pilot-%j.out

# CTRL_BENCH PILOT (infrastructure smoke, not a gate) -- submission approved by the
# user on 2026-12-26. Protocol: docs/experiments/ctrl_bench_protocol_v1.md;
# acceptance: docs/experiments/ctrl_bench_rerun_plan.md section 4.
#
# SCALE IFEval-WC x Qwen3-4B x seed 0 x eight arms (+ the 5-generation TMPC),
# 50 prompts (16 fit / 34 eval), T = 5, cap 2048 tokens: 1,644 vLLM generations plus
# TMPC guideline proposals; RE-Control 96 + 16 + 34 generations in transformers.
# RUNTIME 25-60 min. ASSUMPTIONS: vLLM part ~10 min incl. engine start; RE-Control
# decodes in transformers at ~20 token steps/s with 8 to 32 replies per batch, up to 2048 steps
# per batch, ~10 batches. This line has no measured throughput yet; the pilot
# is what measures it.
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_pilot_qwen3_4b_<arm>_s0/, none
# exists; both runners refuse an existing directory.
# NO pip install. Uses vLLM: do not run beside another vLLM job.

set -euo pipefail

module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm

export HF_HOME=/scratch/hcao2/hf_cache
export HF_HUB_OFFLINE=1
export NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/hcao2/external/Collie
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0

cd /home/hcao2/autoencoder_koopman_core

nvidia-smi -L || true

COMMON="--agent-model Qwen/Qwen3-4B --tag pilot_qwen3_4b --seed 0 --columns ifeval_WC --max-items 50"
time python scripts/ctrl_bench/run.py $COMMON
time python scripts/ctrl_bench/re_control.py $COMMON
python scripts/ctrl_bench/pilot_check.py --tag pilot_qwen3_4b --seed 0
