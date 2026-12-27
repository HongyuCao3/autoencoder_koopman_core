#!/bin/bash
#SBATCH --job-name pdc-ctrl-bench-rectl
#SBATCH --cpus-per-task 8
#SBATCH --mem 96G
#SBATCH --time 10:00:00
#SBATCH --gpus a100:1
#SBATCH --constraint gpu_type_a100_80gb
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ctrl-bench-rectl-%j.out

# E1, THE re_control ARM ONLY, ONE (MODEL, SEED) PER JOB. Protocol v2.1 settings, same
# command as run_ctrl_bench_full.sbatch; the step-size trial (22571452) failed its rule,
# so the grid stays 0.1 / 0.3 / 1 / 3 (ctrl_bench_protocol_v2.md section 5).
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-4B,TAG=qwen3_4b,SEED=1 slurm/run_ctrl_bench_re_control.sbatch
# Approved (user, 2026-12-27): Qwen3-4B seeds 1 2, Qwen3-8B seeds 0 1 2.
#
# SCALE 1,936 training + 320 tuning + 651 eval replies, cap 2048, batch 32.
# RUNTIME Qwen3-4B 2 h (measured, 22557254, 117 min). Qwen3-8B 2-4 h, a guess.
# NEEDS the 80 GB card: 22573536 ran out of memory on a 40 GB one after 31 s.
# QUOTA: method (baseline). ARTIFACTS outputs/ctrl_bench_<TAG>_re_control_s<SEED>/, written
# at the end only; re_control.py refuses an existing directory. Transformers, no vLLM, no
# pip install, so the jobs may run side by side.
set -euo pipefail
: "${MODEL:?}" "${TAG:?}" "${SEED:?}"
module load anaconda3
source activate /scratch/hcao2/envs/sequor_vllm
export HF_HOME=/scratch/hcao2/hf_cache HF_HUB_OFFLINE=1 NLTK_DATA=/home/hcao2/external/nltk_data
export PYTHONNOUSERSITE=1 PYTHONPATH=/home/hcao2/external/Collie
cd /home/hcao2/autoencoder_koopman_core
nvidia-smi -L || true
time python scripts/ctrl_bench/re_control.py --agent-model "$MODEL" --tag "$TAG" --seed "$SEED"
python scripts/ctrl_bench/pilot_check.py --tag "$TAG" --seed "$SEED" --arms re_control
