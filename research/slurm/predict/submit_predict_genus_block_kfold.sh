#!/bin/bash
#SBATCH --job-name=genus_kfold_predict_convnext
#SBATCH --output=logs/predict_genus_kfold_convnext_%j.out
#SBATCH --error=logs/predict_genus_kfold_convnext_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=4

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
mamba activate py312_PRForm

# check cuda is available
if ! nvidia-smi > /dev/null 2>&1; then
    echo "CUDA is not available"
    exit 1
fi
# check pytorch cuda is available
if ! python -c "import torch; print(torch.cuda.is_available())" > /dev/null 2>&1; then
    echo "PyTorch CUDA is not available"
    exit 1
fi

ARCH=convnext
FLANK=5000
MID_CHANNELS=32
DROPOUT=0.4
BATCH_SIZE=36
NEG_RATIO=1000
SPLIT=test

for FOLD in 0 1 2 3 4; do
    FOLD_DIR=/projects/m000151/khoa/repos/PRForm/training_data/genus_block_kfold/fold_${FOLD}
    OUTPUT_DIR=${FOLD_DIR}/output_convnext_v2
    CKPT=${OUTPUT_DIR}/model_best.pth

    echo "=== Predicting fold ${FOLD} split: ${SPLIT} ==="
    python predict.py \
        --checkpoint   "${CKPT}" \
        --data         "${FOLD_DIR}/${SPLIT}.h5" \
        --output_dir   "${OUTPUT_DIR}/predictions_${SPLIT}" \
        --arch         ${ARCH} \
        --flank        ${FLANK} \
        --mid_channels ${MID_CHANNELS} \
        --dropout      ${DROPOUT} \
        --batch_size   ${BATCH_SIZE} \
        --neg_ratio    ${NEG_RATIO}
done

echo "=== Done predictions for all folds ==="
