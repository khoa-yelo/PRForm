#!/bin/bash
#SBATCH --job-name=full_spliceai_predict
#SBATCH --output=logs/predict_full_spliceai_%j.out
#SBATCH --error=logs/predict_full_spliceai_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000151
#SBATCH --gres=gpu:1
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=4

# Predict on the entire training_data_full dataset (train.h5 + val.h5).
# train.h5 = 95% random split, val.h5 = 5% holdout — together they cover
# everything the dataset was built from.
#
# The per-record TSV puts every nucleotide's probability into a comma-
# joined string, so a single full-dataset run blows out memory. We shard
# the input by block index and run one predict.py invocation per shard.
# Shard boundaries are aligned to record boundaries (no record split
# across shards) so each shard's predictions_per_record.tsv is complete
# for the records it covers.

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

ARCH=spliceai
FLANK=5000
MID_CHANNELS=32
DROPOUT=0.4
BATCH_SIZE=36
NEG_RATIO=1000
SHARD_TARGET=20000   # target blocks per shard (record-aligned, may be larger)

DATA_DIR=/projects/m000151/khoa/repos/PRForm/training_data/training_data_full
CKPT=${DATA_DIR}/output_spliceai/model_best.pth
OUT_BASE=${DATA_DIR}/output_spliceai/predictions_full

mkdir -p "${OUT_BASE}"

for SPLIT in train val; do
    H5=${DATA_DIR}/${SPLIT}.h5
    SHARD_FILE=${OUT_BASE}/${SPLIT}_shards.txt

    echo "=== Computing record-aligned shards for ${SPLIT} (target ${SHARD_TARGET} blocks) ==="
    python - <<PY > "${SHARD_FILE}"
import h5py
path = "${H5}"
target = ${SHARD_TARGET}
with h5py.File(path, "r") as f:
    rec = f["metadata"]["record_id"][:]
N = len(rec)
rec_str = [v.decode() if isinstance(v, bytes) else str(v) for v in rec]
# Boundary positions where record_id changes (assumes blocks of one
# record are contiguous, which is how create_training_data_full.py emits them).
edges = [0]
for i in range(1, N):
    if rec_str[i] != rec_str[i-1]:
        edges.append(i)
edges.append(N)
# Greedy pack edge-aligned slices into shards of >= target blocks.
shards = []
start = 0
for e in edges[1:]:
    if e - start >= target:
        shards.append((start, e))
        start = e
if start < N:
    shards.append((start, N))
for s, e in shards:
    print(f"{s} {e}")
PY

    N_SHARDS=$(wc -l < "${SHARD_FILE}")
    echo "    ${SPLIT}: $(awk 'END{print $2}' "${SHARD_FILE}") total blocks across ${N_SHARDS} shards"

    SHARD=0
    while read -r START END; do
        OUT_DIR=${OUT_BASE}/${SPLIT}_shard_$(printf "%03d" ${SHARD})
        echo "=== ${SPLIT} shard ${SHARD}: blocks [${START}, ${END}) -> ${OUT_DIR} ==="

        if [ -f "${OUT_DIR}/predictions_per_record.tsv" ]; then
            echo "    already complete, skipping"
            SHARD=$((SHARD + 1))
            continue
        fi

        python predict.py \
            --checkpoint   "${CKPT}" \
            --data         "${H5}" \
            --output_dir   "${OUT_DIR}" \
            --arch         ${ARCH} \
            --flank        ${FLANK} \
            --mid_channels ${MID_CHANNELS} \
            --dropout      ${DROPOUT} \
            --batch_size   ${BATCH_SIZE} \
            --neg_ratio    ${NEG_RATIO} \
            --start_idx    ${START} \
            --end_idx      ${END}

        SHARD=$((SHARD + 1))
    done < "${SHARD_FILE}"
done

echo "=== Building combined light CSV (no per-nucleotide columns) ==="
LIGHT_CSV=${OUT_BASE}/predictions_per_record_light.csv
python - <<PY
import glob, os, pandas as pd
out_base = "${OUT_BASE}"
light_csv = "${LIGHT_CSV}"
heavy_cols = {
    "per_nucleotide_probs",
    "per_nucleotide_probs_minus1",
    "per_nucleotide_probs_plus1",
}
shards = sorted(glob.glob(os.path.join(out_base, "*_shard_*", "predictions_per_record.tsv")))
print(f"Combining {len(shards)} shard TSVs into {light_csv}")
frames = []
for p in shards:
    df = pd.read_csv(p, sep="\t", usecols=lambda c: c not in heavy_cols)
    df["split"] = os.path.basename(os.path.dirname(p)).split("_shard_")[0]
    frames.append(df)
combined = pd.concat(frames, ignore_index=True)
combined.to_csv(light_csv, index=False)
print(f"Wrote {len(combined)} records to {light_csv}")
PY

echo "=== Done predictions for full dataset ==="
echo "Per-shard outputs under ${OUT_BASE}/{train,val}_shard_NNN/"
echo "Combined light CSV (no per-nt columns): ${LIGHT_CSV}"
echo "To also concatenate the full per-record TSVs (heavy):"
echo "  awk 'FNR==1 && NR!=1 {next} {print}' ${OUT_BASE}/{train,val}_shard_*/predictions_per_record.tsv > ${OUT_BASE}/predictions_per_record.tsv"
