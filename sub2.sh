#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=60
#SBATCH --job-name=python3
#SBATCH --error=%J.err
#SBATCH --output=%J.out
#SBATCH --partition=gpu
#SBATCH -v
#
source /apps/codes/anaconda3/etc/profile.d/conda.sh
conda activate schnet
cd $SLURM_SUBMIT_DIR
#if [ $SLURM_CPUS_PER_TASK=“” ]
export OMP_NUM_THREADS=24
#then
#  echo "export OMP_NUM_THREADS=1"
#else
#  echo “export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}”
#fi
python3 schnet.py --use_optuna_params --seed 42
