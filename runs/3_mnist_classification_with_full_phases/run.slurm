#!/bin/bash

#SBATCH --job-name=mnist_classification_initial
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=16G
#SBATCH --account=phys036784
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=compute

module --force purge
module load languages/python/3.14

export CACHE_BASE="$HOME/work/CACHE"
export JOB_CACHE_DIR="${CACHE_BASE}/${SLURM_JOB_NAME}-${SLURM_JOB_ID}"

mkdir -p ${JOB_CACHE_DIR}
rm -rf "${JOB_CACHE_DIR}"/*

cd $HOME/cweb-runs

source venv/bin/activate

python -m runs.3_mnist_classification_with_full_phases.run
