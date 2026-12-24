#!/usr/bin/env bash
#
#SBATCH --job-name=deep_imc_nr_objects_single
#SBATCH --output=./outputs/deep_imc_nr_objects_single.txt
#SBATCH --ntasks=1
#SBATCH --time=10-00:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=256G

#
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
#SBATCH --job-name=senet_cc_compare
#SBATCH --output=res_cc_compare.txt

unset SLURM_EXPORT_ENV

module load python/3.9-anaconda
module load gcc/11.2.0
# source $WORK/python_virtual_envs/doubly_robust_env/bin/activate # activate the python virtual environment
conda activate clustering_env

# debug info
hostname
which python3
nvidia-smi

env

# pip install -U pip setuptools wheel
# train
python3 ./generic_self_expressive_multiview_clustering_senet_style_csv_output.py --clusters=6,2,3 \
--pretrain-epochs=1000 \
--joint-epochs=2000 \
--view-epochs=3000 \
--batch-size=1024 \
--checkpoint=./outputs/nr_objects_v3.pt \
--visualization=./outputs/nr_objects_v3.html \
--dataset=nr_objects \
--self-expression-neighbor=256 \
--tensorboard-log-dir=./outputs/runs_nr_objects \
--augmentation-roles=color,material,shape   \
--experiment-name=with_augmentation_larger_weights \
--dataset-path=/home/hpc/v100dd/v100dd15/data/enrc_data/nr_objects >> ./outputs/deep_imc_nr_objects_single_out.txt

