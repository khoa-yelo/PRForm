#!/bin/bash
#SBATCH --job-name=sequence_convnext
#SBATCH --output=logs/train_sequence_convnext_%A_%a.out
#SBATCH --error=logs/train_sequence_convnext_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# Train PRFormNeXt (--arch convnext) at flank=5000 (PRFormNeXt_10k)
# across all five folds of the sequence-random split.
# Array index selects fold (0-4).

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
mamba activate py312_PRForm

if ! nvidia-smi > /dev/null 2>&1; then
    echo "CUDA is not available"
    exit 1
fi
if ! python -c "import torch; print(torch.cuda.is_available())" > /dev/null 2>&1; then
    echo "PyTorch CUDA is not available"
    exit 1
fi

FLANK=5000

FOLD=${SLURM_ARRAY_TASK_ID}
FOLD_DIR=/projects/m000151/khoa/repos/PRForm/training_data/sequence_random_kfold/fold_${FOLD}
OUTPUT_DIR=${FOLD_DIR}/output_convnext_v2

echo "=== Training fold ${FOLD} | arch=convnext | flank=${FLANK} ==="
echo "    output_dir=${OUTPUT_DIR}"

python train.py \
    --train_data ${FOLD_DIR}/train.h5 \
    --val_data ${FOLD_DIR}/val.h5 \
    --output_dir ${OUTPUT_DIR} \
    --arch convnext \
    --batch_size 36 \
    --num_epochs 50 \
    --learning_rate 0.001 \
    --flank ${FLANK} \
    --mid_channels 32 \
    --dropout 0.4 \
    --warmup_epochs 5 \
    --augment \
    --pos_weight 2.0 \
    --seed 42

echo "=== Done fold ${FOLD} | arch=convnext | flank=${FLANK} ==="
