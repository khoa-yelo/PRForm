#!/bin/bash
#SBATCH --job-name=prform_predict_production
#SBATCH --output=logs/predict_production_%j.out
#SBATCH --error=logs/predict_production_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=4

# Production inference: FASTA -> PRForm -> PRFormCalibrator -> probability profile.
# Edit FASTA / OUTPUT_DIR for the run; CHECKPOINT / CALIBRATOR default to the
# full-dataset spliceai model.

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
mamba activate py312_PRForm

if ! nvidia-smi > /dev/null 2>&1; then
    echo "CUDA is not available"; exit 1
fi
if ! python -c "import torch; print(torch.cuda.is_available())" > /dev/null 2>&1; then
    echo "PyTorch CUDA is not available"; exit 1
fi

CHECKPOINT=/projects/m000151/khoa/repos/PRForm/training_data/training_data_full/output_spliceai/model_best.pth
CALIBRATOR=/projects/m000151/khoa/repos/PRForm/training_data/training_data_full/output_spliceai/calibrator/calibrator.joblib

FASTA=${1:-input.fasta}
OUTPUT_DIR=${2:-results_$(date +%Y%m%d_%H%M%S)}

ARCH=spliceai
FLANK=5000
BLOCK_LEN=15000
MID_CHANNELS=32
DROPOUT=0.4
BATCH_SIZE=36
TOP_K=3

echo "=== Production prediction ==="
echo "    fasta=${FASTA}"
echo "    checkpoint=${CHECKPOINT}"
echo "    calibrator=${CALIBRATOR}"
echo "    output_dir=${OUTPUT_DIR}"

python predict_production.py \
    --fasta        "${FASTA}" \
    --checkpoint   "${CHECKPOINT}" \
    --calibrator   "${CALIBRATOR}" \
    --output_dir   "${OUTPUT_DIR}" \
    --arch         ${ARCH} \
    --flank        ${FLANK} \
    --block_len    ${BLOCK_LEN} \
    --mid_channels ${MID_CHANNELS} \
    --dropout      ${DROPOUT} \
    --batch_size   ${BATCH_SIZE} \
    --top_k        ${TOP_K}

echo "=== Done ==="
echo "Outputs:"
echo "  ${OUTPUT_DIR}/predictions.h5"
echo "  ${OUTPUT_DIR}/predictions_summary.csv"
echo "  ${OUTPUT_DIR}/predict_production.log"
