#!/bin/bash
#SBATCH --job-name pdc-lift-analyze
#SBATCH --cpus-per-task 16
#SBATCH --mem 24G
#SBATCH --time 01:00:00
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/lift-analyze-%j.out
# CPU ONLY. Writes results/lifting_ceiling/ (refuses to overwrite). NO pip install.
set -euo pipefail
: "${STORE:?}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=16
cd /home/hcao2/autoencoder_koopman_core
time /scratch/hcao2/envs/dkvar/bin/python scripts/probe_lifting_ceiling.py analyze --store "$STORE"
