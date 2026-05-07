#!/bin/bash
#SBATCH --job-name=prform_train_full_convnext
#SBATCH --output=logs/train_full_convnext_%j.out
#SBATCH --error=logs/train_full_convnext_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4

# Final production run: train PRFormNeXt_10k on the full dataset.
# Val set is the 5% random holdout from create_training_data_full.py and is
# used only for convergence monitoring (model_best.pth is saved on val loss).
#
# Epoch budget (20) and warmup (2 ≈ 10% of total) are chosen from the
# genus-block kfold runs, analyzed in step-space (batch=36):
#   - mean plateau (99% of peak val PR-AUC): ~34k steps
#   - mean best val PR-AUC: ~43k steps
#   - mean best val loss:   ~48k steps
# Full has 177,246 train samples → 4,924 steps/epoch.
# 20 epochs ≈ 100k steps; 10% warmup preserves the LR-shape the folds saw,
# leaving ~75k steps in the cosine tail to capture late polish (the kfold
# late-run gains came at ~75% of peak LR, which this schedule reproduces).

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
OUTPUT_DIR=${DATA_DIR}/output_convnext_v2

echo "=== Training full dataset | arch=convnext | flank=${FLANK} ==="
echo "    output_dir=${OUTPUT_DIR}"

python train.py \
    --train_data ${DATA_DIR}/train.h5 \
    --val_data ${DATA_DIR}/val.h5 \
    --output_dir ${OUTPUT_DIR} \
    --arch convnext \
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
