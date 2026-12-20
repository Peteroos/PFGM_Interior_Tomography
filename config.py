"""Geometry, checkpoint path and FORCE-Interior hyperparameters.

Every script reads its defaults from here. The values are the ones reported in
the FORCE-Interior paper (Supplementary Sec. I); change them here, not in the
scripts.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# CT geometry: 2D parallel beam, centred interior ROI
# ---------------------------------------------------------------------------
IMAGE_SIZE = 512
NUM_VIEWS = 720                       # equally spaced over [0, pi)
DET_COUNT = 736                       # detector bins covering the full FOV (unit spacing)
DET_SPACING = 1.0
ANGLE_MAX = 3.141592653589793
ROI_RADIUS_PX = 128                   # default ROI radius; the paper also uses 96 and 160
I0 = 1e6                              # photons per detector bin (main setting); 0 = noiseless
ASTRA_PROJ_TYPE = "cuda"              # "cuda" (GPU) or "linear" (CPU)
MU_WATER = 0.0192                     # mm^-1, HU <-> linear attenuation

# ---------------------------------------------------------------------------
# Full-FOV OS-SART warm start (TIGRE)
# ---------------------------------------------------------------------------
SART_ITER = 30
SART_BLOCK = 45                       # 720 views / 45 = 16 ordered subsets

# ---------------------------------------------------------------------------
# PFGM++ prior (unconditional, trained on Mayo full-dose CT)
# ---------------------------------------------------------------------------
FORCE_CKPT = os.path.join(ROOT, "checkpoints", "model_028.pth")
PRIOR_HU_MIN = -1024.0                # [PRIOR_HU_MIN, PRIOR_HU_MAX] HU <-> [-1, 1]
PRIOR_HU_MAX = 3071.0
PFGM_D = 2048                         # PFGM++ augmented dimensionality
FORCE_NUM_RES_BLOCKS = 3              # must match the checkpoint
FORCE_CHANNEL_MULT = "1,2,4,8,16"

# ---------------------------------------------------------------------------
# FORCE-Interior sampler
# ---------------------------------------------------------------------------
STEPS = 50                            # Heun steps (99 network evaluations)
SOLVER = "heun"
T_START = 0.6                         # start point on the EDM schedule for the warm start
DC_ITER = 3                           # OS-SART iterations per sampling step
DC_SUBSETS = 16                       # ordered subsets in each OS-SART iteration
DC_RELAX = 1.0                        # OS-SART relaxation factor omega
LAMBDA_TV = 0.003                     # Chambolle TV proximal weight
TV_ITER = 5                           # inner Chambolle iterations

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
DISPLAY_WINDOW = (-160.0, 240.0)      # HU window of every written PNG
