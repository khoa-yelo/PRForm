#!/usr/bin/env bash
#SBATCH --job-name=func_groups
#SBATCH --output=slurm-%j.out
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --account marlowe-m000151
#SBATCH --partition preempt

# Joint pipeline:
#   slippage_protein.csv  +  test_predictions_all_folds_protein.csv
#   -> combined FASTA (source-tagged IDs)
#   -> mmseqs easy-cluster (30% id, 80% cov)
#   -> eggNOG-mapper on cluster reps
#   -> per-input annotated CSVs (flat for slippage, wide pos1/2/3 for test predictions)
#
# Submit with:  sbatch run.sh

set -euo pipefail

# source "$(conda info --base)/etc/profile.d/conda.sh"
# mamba activate py312_PRForm

THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-32}}"

REPO_ROOT="${REPO_ROOT:-/projects/m000151/khoa/repos/PRForm}"
SCRIPT_DIR="$REPO_ROOT/scripts/functional_groups"

SLIP_CSV="${SLIP_CSV:-$REPO_ROOT/data/slippage_protein.csv}"
TEST_CSV="${TEST_CSV:-$REPO_ROOT/data/prediction_proteins/test_predictions_all_folds_protein.csv}"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/data/functional_groups_joint}"
EGGNOG_DIR="${EGGNOG_DIR:-/projects/m000151/khoa/data/eggnog_db}"
MIN_SEQ_ID="${MIN_SEQ_ID:-0.3}"
COVERAGE="${COVERAGE:-0.8}"
EMAPPER_TAX="${EMAPPER_TAX:-}"

FASTA="$OUT_DIR/combined.faa"
CLUSTER_PREFIX="$OUT_DIR/cluster"
REP_FASTA="${CLUSTER_PREFIX}_rep_seq.fasta"
CLUSTER_TSV="${CLUSTER_PREFIX}_cluster.tsv"
TMP_DIR="$OUT_DIR/tmp_mmseqs"
EMAPPER_OUT="$OUT_DIR/emapper"
SLIP_OUT="$OUT_DIR/slippage_protein.annotated.csv"
TEST_OUT="$OUT_DIR/test_predictions.annotated.csv"

mkdir -p "$OUT_DIR" "$TMP_DIR" "$EMAPPER_OUT"

echo "[$(date)] step 1/4  CSVs -> combined FASTA"
python "$SCRIPT_DIR/csv_to_fasta.py" \
    --input "slip:flat:$SLIP_CSV" \
    --input "test:multi_pos:$TEST_CSV" \
    --fasta "$FASTA"

echo "[$(date)] step 2/4  mmseqs easy-cluster (min-seq-id=$MIN_SEQ_ID cov=$COVERAGE)"
mmseqs easy-cluster "$FASTA" "$CLUSTER_PREFIX" "$TMP_DIR" \
    --min-seq-id "$MIN_SEQ_ID" \
    -c "$COVERAGE" \
    --cov-mode 0 \
    --cluster-mode 0 \
    --threads "$THREADS"
n_reps=$(grep -c '^>' "$REP_FASTA")
echo "[$(date)] clustered into $n_reps representatives"

echo "[$(date)] step 3/4  eggNOG-mapper on representatives"
EMAPPER_ARGS=(
    -i "$REP_FASTA"
    -o emapper
    --output_dir "$EMAPPER_OUT"
    --data_dir "$EGGNOG_DIR"
    -m diamond
    --cpu "$THREADS"
    --override
)
if [[ -n "$EMAPPER_TAX" ]]; then
    EMAPPER_ARGS+=(--tax_scope "$EMAPPER_TAX")
fi
emapper.py "${EMAPPER_ARGS[@]}"

echo "[$(date)] step 4/4  join annotations back to per-input CSVs"
python "$SCRIPT_DIR/join_annotations.py" \
    --cluster-tsv "$CLUSTER_TSV" \
    --emapper "$EMAPPER_OUT/emapper.emapper.annotations" \
    --input "slip:flat:$SLIP_CSV:$SLIP_OUT" \
    --input "test:multi_pos:$TEST_CSV:$TEST_OUT"

echo "[$(date)] done"
echo "  $SLIP_OUT"
echo "  $TEST_OUT"
