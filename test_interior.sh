#!/bin/bash
# FORCE-Interior end to end: simulate the interior measurement, then reconstruct.
#
#   bash test_interior.sh <gt_dir> [data_dir] [result_dir] [radius] [I0]
#
#   gt_dir      ground-truth slices, <gt_dir>/<patient>/<slice>.npy (HU)
#   data_dir    simulated interior data   (default data/interior_r128_1e6)
#   result_dir  reconstructions           (default results/force_interior)
#   radius      ROI radius in pixels      (default 128; paper: 96 / 128 / 160)
#   I0          photons per detector bin  (default 1e6; 0 = noiseless)
#
# Sampler hyperparameters are the paper's and live in config.py.
# Set PATIENTS=L333,L506 to restrict to some patient folders,
# NUM_SLICES=N to run only the first N slices.
set -e
cd "$(dirname "$0")"

GT_DIR=${1:?usage: bash test_interior.sh <gt_dir> [data_dir] [result_dir] [radius] [I0]}
DATA_DIR=${2:-data/interior_r128_1e6}
RESULT_DIR=${3:-results/force_interior}
RADIUS=${4:-128}
I0=${5:-1e6}

# TIGRE needs the CUDA runtime of the conda env
if [ -n "$CONDA_PREFIX" ]; then
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
fi

echo "[1/2] simulating interior data (r=${RADIUS}px, I0=${I0}) -> ${DATA_DIR}"
python prepare_interior_data.py --src "${GT_DIR}" --dst "${DATA_DIR}" \
    --radius "${RADIUS}" --I0 "${I0}" \
    --patients "${PATIENTS:-}" --num_slices "${NUM_SLICES:-0}"

echo "[2/2] FORCE-Interior reconstruction -> ${RESULT_DIR}"
python test_interior_force.py --data_dir "${DATA_DIR}" --result_dir "${RESULT_DIR}"
