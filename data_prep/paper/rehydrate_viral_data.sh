#!/usr/bin/env bash
set -euo pipefail

ZIP_PATH="${1:-viral_all_dehydrated.zip}"
OUTPUT_DIR="${2:-data/viral_data_all}"

if ! command -v datasets >/dev/null 2>&1; then
  echo "Error: the 'datasets' CLI is not available in PATH." >&2
  exit 1
fi

if [[ ! -f "${ZIP_PATH}" ]]; then
  echo "Error: zip file not found: ${ZIP_PATH}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${OUTPUT_DIR}/ncbi_dataset" ]]; then
  unzip -q "${ZIP_PATH}" -d "${OUTPUT_DIR}"
fi

datasets rehydrate --directory "${OUTPUT_DIR}"
python3 data_prep/paper/prepare_viral_data.py --root "${OUTPUT_DIR}" --subset-mode copy
