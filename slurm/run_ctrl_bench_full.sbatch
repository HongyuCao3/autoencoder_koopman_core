#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-full
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 10:00:00
#SBATCH --gpus a100:1
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-full-%x-%j.out

# E1 + E2 FULL RUN, ONE (MODEL, SEED) PER JOB. Protocol v2.1:
# docs/experiments/ctrl_bench_protocol_v2.md; readings D-C1 to D-C4 are signed there
# and in ctrl_bench_rerun_plan.md section 6.
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-4B,TAG=qwen3_4b,SEED=0 slurm/run_ctrl_bench_full.sbatch
# Only Qwen3-4B seed 0 is approved (user, 2026-12-26); every other cell needs a ruling.
#
# SCALE per job: 322 fit / 651 eval prompts, eleven columns, T = 5, cap 2048.
# RUNTIME 2-4 h for Qwen3-4B on an A100. ASSUMPTIONS: vLLM arms scaled from the v2
# pilot (22556248: ~11 min for 50 prompts, linear bound 3.9 h, larger batches are
# faster); RE-Control ~95-110 batches at 0.5-1 min each.
# QUOTA: method (excite: identification; the rest: closed-loop evaluation).
# ARTIFACTS persona_drift_control/outputs/ctrl_bench_<TAG>_<arm>_s<SEED>/; both
# runners refuse an existing directory. Arms are written one by one as they finish.
# NO pip install. Uses vLLM: do not run beside another vLLM job.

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

cd /home/hcao2/autoencoder_koopman_core

nvidia-smi -L || true

COMMON="--agent-model $MODEL --tag $TAG --seed $SEED"
time python scripts/ctrl_bench/run.py $COMMON
time python scripts/ctrl_bench/re_control.py $COMMON
python scripts/ctrl_bench/pilot_check.py --tag "$TAG" --seed "$SEED"
