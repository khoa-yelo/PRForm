#!/bin/bash
#SBATCH --job-name=prform_train_full_spliceai
#SBATCH --output=logs/train_full_spliceai_%j.out
#SBATCH --error=logs/train_full_spliceai_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4

# Final production run: train PRForm_10k (model.py) on the full dataset.
# Val set is the 5% random holdout from create_training_data_full.py and is
# used only for convergence monitoring (model_best.pth is saved on val loss).
#
# Same epoch budget / warmup as the convnext full run so the two are
# directly comparable. See submit_train_full_convnext.sh for the
# step-space rationale derived from the genus-block kfold runs.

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
DATA_DIR=/scratch/m000151/khoa/training_data/full
OUTPUT_DIR=${DATA_DIR}/output_spliceai

echo "=== Training full dataset | arch=spliceai | flank=${FLANK} ==="
echo "    output_dir=${OUTPUT_DIR}"

python train.py \
    --train_data ${DATA_DIR}/train.h5 \
    --val_data ${DATA_DIR}/val.h5 \
    --output_dir ${OUTPUT_DIR} \
    --arch spliceai \
    --batch_size 36 \
    --num_epochs 20 \
    --learning_rate 0.001 \
    --flank ${FLANK} \
    --mid_channels 32 \
    --dropout 0.4 \
    --warmup_epochs 2 \
    --augment \
    --pos_weight 2.0 \
    --seed 42

echo "=== Done full training ==="
