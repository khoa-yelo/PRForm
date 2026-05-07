#!/bin/bash
#SBATCH --job-name=prform_datasets_full
#SBATCH --output=logs/create_datasets_full_%j.out
#SBATCH --error=logs/create_datasets_full_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
mamba activate py312_PRForm

OUTDIR=/scratch/m000151/khoa/training_data/full

echo "=== Building training_data.csv (95% train / 5% val for monitoring) ==="
python ../scripts/create_training_data_full.py --outdir ${OUTDIR}

echo "=== Creating h5 datasets ==="
python ./utils/create_datasets.py \
    --csv ${OUTDIR}/training_data.csv \
    --format h5 \
    --outdir ${OUTDIR}

echo "=== Done ==="
