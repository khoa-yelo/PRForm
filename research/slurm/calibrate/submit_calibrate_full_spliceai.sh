#!/bin/bash
#SBATCH --job-name=prform_calibrate_full
#SBATCH --output=logs/calibrate_full_spliceai_%j.out
#SBATCH --error=logs/calibrate_full_spliceai_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151   
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=4

# Fit a PRFormCalibrator on the per-shard predictions.h5 files emitted
# by submit_predict_full_spliceai.sh. CPU-only — isotonic regression +
# stream reads from h5. See calibrator.py for the saved model interface.

mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
mamba activate py312_PRForm

PREDICTIONS_ROOT=/projects/m000151/khoa/repos/PRForm/training_data/training_data_full/output_spliceai/predictions_full
OUTPUT_DIR=/projects/m000151/khoa/repos/PRForm/training_data/training_data_full/output_spliceai/calibrator

NEG_RATIO=1000
FLANK_K=3
SEED=42

echo "=== Fitting calibrator ==="
echo "    predictions_root=${PREDICTIONS_ROOT}"
echo "    output_dir=${OUTPUT_DIR}"
echo "    neg_ratio=${NEG_RATIO}  flank_k=${FLANK_K}  seed=${SEED}"

python calibrate.py fit \
    --predictions_root "${PREDICTIONS_ROOT}" \
    --output_dir       "${OUTPUT_DIR}" \
    --neg_ratio        ${NEG_RATIO} \
    --flank_k          ${FLANK_K} \
    --seed             ${SEED}

echo "=== Done calibration ==="
echo "Saved:"
echo "  ${OUTPUT_DIR}/calibrator.joblib"
echo "  ${OUTPUT_DIR}/calibration_metrics.json"
echo "  ${OUTPUT_DIR}/calibration_curves.png"
