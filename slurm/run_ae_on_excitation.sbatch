#!/bin/bash
#SBATCH --job-name pdc-ae-excite
#SBATCH --cpus-per-task 16
#SBATCH --mem 32G
#SBATCH --time 01:30:00
#SBATCH --output /home/hcao2/autoencoder_koopman_core/slurm/logs/ae-excite-%j.out
# CPU ONLY, exploratory. scripts/probe_ae_on_excitation.py. 84 fits on 16 cores, ~5-20 min
# (a guess). Writes results/ae_on_excitation/ (refuses to overwrite). NO pip install.
set -euo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
cd /home/hcao2/autoencoder_koopman_core
time /scratch/hcao2/envs/dkvar/bin/python scripts/probe_ae_on_excitation.py
