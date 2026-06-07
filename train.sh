#!/bin/bash
# =============================================================================
# Unconditional PFGM training on Mayo full-dose CT (3mm slices, FORCE paper)
# =============================================================================
#
# Requirements:
#   - conda env "interior_train" with torch + numpy + scipy + tqdm + pydicom
#   - Mayo CT slices already converted to .npy under DATA_DIR
#       (run convert_dicom_to_npy.py once if needed)
#
# Resources (single RTX A4000, 16 GB):
#   batch_size=2 @ 512x512 fp16  ~= 13 GB
#   batch_size=1 @ 512x512 fp16  ~=  9 GB
# =============================================================================

set -e

# --- conda ----------------------------------------------------------------
source /home/mars/miniconda3/etc/profile.d/conda.sh
conda activate interior_train

# --- config ---------------------------------------------------------------
NUM_GPUS=1
DATA_DIR="./data/mayo_npy_3mm"
CKPT=""          # leave empty for from-scratch training

# --- run ------------------------------------------------------------------
cd "$(dirname "$0")"

if [ "${NUM_GPUS}" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=${NUM_GPUS}"
else
    LAUNCH="python"
fi

${LAUNCH} train_pfgm.py \
    --data_dir "${DATA_DIR}" \
    --image_size 512 \
    --in_channels 1 \
    --out_channels 1 \
    --channel_mult 1,2,4,8,16 \
    --num_res_blocks 1 \
    --batch_size 2 \
    --use_fp16 True \
    --lr 1e-4 \
    #--lr_anneal_steps 500000 \
    --lr_anneal_steps 180000 \
    --max_norm 1.0 \
    --save_interval 5000 \
    --log_interval 100 \
    --checkpointdir checkpoints_pfgm \
    --resume_checkpoint "${CKPT}"
