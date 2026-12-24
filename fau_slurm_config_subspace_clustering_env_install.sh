#!/usr/bin/env bash
#
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --job-name=deep_imc_nr_objects_single
#SBATCH --output=./outputs/pkg_install.txt


unset SLURM_EXPORT_ENV

# module load python/3.9-anaconda
# module load gcc/11.2.0
module add python
# source $WORK/python_virtual_envs/doubly_robust_env/bin/activate # activate the python virtual environment
conda activate subspace_clustering_env

# debug info
hostname
which python3
nvidia-smi

env

# pip install -U pip setuptools wheel
# train
python -m pip install --upgrade -r requirements_no_versions.txt


