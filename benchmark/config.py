"""
Unified configuration for the interior tomography benchmark.

Edit the paths and parameters here — all scripts read from this file.
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DICOM_INPUT_DIR = os.environ.get(
    "MAYO_DICOM_DIR",
    "/mnt/d/L096/DICOM-CT-PD_FD",
)

NPY_OUTPUT_DIR = os.environ.get("NPY_OUTPUT_DIR", "./data/mayo_npy")
INTERIOR_DATA_DIR = os.environ.get("INTERIOR_DATA_DIR", "./data/interior_data")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "./results/benchmark")

PYTHON_BIN = os.environ.get(
    "PYTHON_BIN",
    "/root/miniconda3/envs/pfgm_uncond/bin/python",
)

# ---------------------------------------------------------------------------
# Patient / data
# ---------------------------------------------------------------------------
PATIENT = "L096"
MAX_SLICES = int(os.environ.get("MAX_SLICES", "0"))

# ---------------------------------------------------------------------------
# CT Geometry
# ---------------------------------------------------------------------------
IMAGE_SIZE = 512
NUM_VIEWS = 720
DET_COUNT = 736
ROI_RADIUS_PX = 128
DET_COUNT_ROI = 2 * ROI_RADIUS_PX   # = 256
DET_SPACING = 1.0
ANGLE_MAX = 3.141592653589793

# ---------------------------------------------------------------------------
# ASTRA backend
# ---------------------------------------------------------------------------
ASTRA_PROJ_TYPE = "cuda"    # "cuda" (GPU) or "linear" (CPU)

# ---------------------------------------------------------------------------
# OS-SART parameters
# ---------------------------------------------------------------------------
SART_ITER = 30
SART_SUBSETS = 16

# ---------------------------------------------------------------------------
# OS-SART + TV parameters
# ---------------------------------------------------------------------------
TV_APPLY_EVERY = 5
TV_LAMBDA = 0.003
TV_INNER_ITER = 20

# ---------------------------------------------------------------------------
# FBPConvNet parameters
# ---------------------------------------------------------------------------
FBPCONVNET_BATCH_SIZE = 1
FBPCONVNET_EPOCHS = 151
FBPCONVNET_LR_START = 1e-2
FBPCONVNET_LR_END = 1e-3
FBPCONVNET_MOMENTUM = 0.99
FBPCONVNET_GRAD_MAX = 0.01
FBPCONVNET_TRAIN_RATIO = 0.9

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
MODEL_HU_LO = 0.0
MODEL_HU_HI = 2000.0
DISPLAY_WINDOW = (-160.0, 240.0)
FIGURE_DPI = 150
