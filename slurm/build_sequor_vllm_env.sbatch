#!/bin/bash
#SBATCH --job-name pdc-build-sequor-vllm
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --time 02:00:00
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/build-sequor-vllm-%j.out

# Rebuilds /scratch/hcao2/envs/sequor_vllm after the scratch purge found on
# 2026-12-26. CPU only. RUN ON A COMPUTE NODE: it has glibc 2.28, while the
# interactive container has 2.41 and picks wheels the compute nodes cannot load.
# Versions are pinned to the 2026-11-05 build that ran 19443006 / 19460705.
# PYTHONNOUSERSITE=1: ~/.local holds an old cu12 stack that poisons pip.

set -euo pipefail
module load anaconda3
export PYTHONNOUSERSITE=1

ENV_PREFIX=/scratch/hcao2/envs/sequor_vllm
if [ -d "$ENV_PREFIX" ]; then
  echo "REFUSING: $ENV_PREFIX already exists."
  exit 1
fi

ldd --version | head -1
conda create -y -p "$ENV_PREFIX" python=3.11
source activate "$ENV_PREFIX"
WHEELS=$(mktemp -d)
python -m pip install /home/hcao2/wheels/llguidance/1.7.6/abi3-glibc2.28/llguidance-1.7.6-cp39-abi3-linux_x86_64.whl
python -m pip install vllm==0.28.0 torch==2.13.0 transformers==5.16.1 llguidance==1.7.6 \
  pandas pyarrow pytest dill nltk rich \
  absl-py langdetect immutabledict emoji 'syllapy>=0.8.0' httpx tqdm 'pydantic>=2' pydantic-settings
# Not on PyPI: install the pinned official clone (36e538d), non-editable.
IFB=$(mktemp -d); cp -r /home/hcao2/external/IFBench/. "$IFB"
python -m pip install --no-deps "$IFB"
export NLTK_DATA=/home/hcao2/external/nltk_data
python -m pip download --platform manylinux_2_28_x86_64 --only-binary=:all: --no-deps \
  -d "$WHEELS" "cryptography==$(python -c 'import importlib.metadata as m; print(m.version("cryptography"))')"
python -m pip install --force-reinstall --no-deps "$WHEELS"/cryptography-*.whl

echo "=== import test on $(hostname) ==="
python - <<'PY'
import sys, torch, transformers, vllm, cryptography, llguidance, ifbench, pandas
from vllm import LLM, SamplingParams
print("python", sys.version.split()[0], "torch", torch.__version__, "vllm", vllm.__version__,
      "transformers", transformers.__version__)
from ifbench import instructions_registry
print("ifbench checkers", len(instructions_registry.INSTRUCTION_DICT))
PY
python -m pip freeze > /home/hcao2/autoencoder_koopman_core/slurm/logs/sequor_vllm_freeze_$SLURM_JOB_ID.txt
echo "=== env built ==="
