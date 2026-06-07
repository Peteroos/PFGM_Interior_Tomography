#!/bin/bash
# =============================================================================
# FORCE for Interior Tomography on the AAPM-Mayo 3mm dataset
# =============================================================================
#
# Two stages:
#   (1) prepare_interior_data.py  -- simulate truncated sinograms + initial
#                                     ROI SART reconstructions for the test
#                                     patients (L333, L506).
#   (2) test_interior_force.py    -- run FORCE sampling on each test slice
#                                     using the pre-trained PFGM++ prior at
#                                     `checkpoints_pfgm/model_075.pth`.
#
# Conditioning rationale (from the FORCE paper §II-C):
#   - Interior tomography projections are clean (no photon noise) but
#     truncated -> use *OS-SART* data fidelity (same family as the sparse-view
#     CT setting), TV regularisation on the denoised intermediate, and
#     momentum acceleration.  See `diffusion/edm.py::conditioning`.
#   - Phase II (mid-noise) initialisation (`--t_start ~ 0.4`) lets the prior
#     suppress truncation cupping while keeping anatomical structure.
# =============================================================================

set -e
cd "$(dirname "$0")"

# --- conda ----------------------------------------------------------------
source /home/mars/miniconda3/etc/profile.d/conda.sh
conda activate interior_train

# --- paths ----------------------------------------------------------------
DATA_DIR="./data/mayo_npy_3mm"
INTERIOR_DATA_DIR="./data/interior_3mm"
RESULT_DIR="./results/interior_force"
WEIGHT="./checkpoints_pfgm/model_075.pth"

# --- geometry -------------------------------------------------------------
IMAGE_SIZE=512
NUM_VIEWS=720
DET_COUNT=736          # full FoV detector
ROI_RADIUS_PX=128      # interior ROI radius (256-pixel diameter window)
SART_ITER=5
SART_SUBSETS=16

# --- FORCE sampler --------------------------------------------------------
STEPS=50
SOLVER="heun"
T_START=0.4            # Phase II initialisation
COND_METHOD="sart"
COND_ITER=1
COND_GROUP=16
TV_DENOISE="tv"
LAMBDA_TV=0.005
TV_ITER=10
CONDITION_END=0.0

# --- which test patients --------------------------------------------------
# Mayo split (matches the FORCE paper: 8 train / 2 test = 1923 / 455 slices).
TEST_PATIENTS="L333,L506"

# =========================================================================
echo "[1/2] Preparing interior tomography test data..."
python prepare_interior_data.py \
    --input_dir   "${DATA_DIR}" \
    --output_dir  "${INTERIOR_DATA_DIR}" \
    --patients    "${TEST_PATIENTS}" \
    --image_size  ${IMAGE_SIZE} \
    --num_views   ${NUM_VIEWS} \
    --det_count   ${DET_COUNT} \
    --roi_radius_px ${ROI_RADIUS_PX} \
    --sart_iter   ${SART_ITER} \
    --sart_subsets ${SART_SUBSETS} \
    --device      cuda \
    --astra_proj_type cuda \
    --max_per_patient ${MAX_PER_PATIENT:-0}

echo
echo "[2/2] Running FORCE sampling for interior tomography..."
python test_interior_force.py \
    --weight      "${WEIGHT}" \
    --data_dir    "${INTERIOR_DATA_DIR}" \
    --result_dir  "${RESULT_DIR}" \
    --patients    "${TEST_PATIENTS}" \
    --num_samples ${NUM_SAMPLES:-0} \
    --image_size  ${IMAGE_SIZE} \
    --in_channels 1 --out_channels 1 \
    --channel_mult 1,2,4,8,16 --num_res_blocks 1 \
    --steps       ${STEPS} \
    --solver      ${SOLVER} \
    --t_start     ${T_START} \
    --condition_method ${COND_METHOD} \
    --condition_iter   ${COND_ITER} \
    --condition_group  ${COND_GROUP} \
    --condition_end    ${CONDITION_END} \
    --tv_denoise   ${TV_DENOISE} \
    --lambda_tv    ${LAMBDA_TV} \
    --tv_iter      ${TV_ITER} \
    --astra_proj_type cuda \
    --use_fp16 False

echo
echo "Done. Reconstructions + metrics under ${RESULT_DIR}"
