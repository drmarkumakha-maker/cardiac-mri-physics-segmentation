"""Frozen settings for the CMRxRecon physics study.

Every value here is part of the pre-registration. Edit only BEFORE running
cmrx_freeze.py; after freezing, scripts 02-05 refuse to run if this file changes.
"""
import os

# ---------------------------------------------------------------- paths
DRIVE_ROOT = os.environ.get("CMRX_ROOT", "/content/drive/MyDrive/cmrx_physics_study")
DATA_ROOT = os.path.join(DRIVE_ROOT, "data")          # downloaded CMRxRecon folders go here
WORK = os.path.join(DRIVE_ROOT, "work")               # all outputs
PROTOCOL_PDF = os.path.join(DRIVE_ROOT, "protocol.pdf")  # export of the protocol doc, hashed at freeze

# ---------------------------------------------------------------- data
SPLIT_SEED = 20261217
N_TEST, N_DEV, MIN_SUBJECTS = 20, 20, 60
# Geometry and intensity exactly as the thesis data.py load_volume: canonical orientation, per-volume
# 1st-99th percentile clipping to [-1, 1], zero-centred padding to a square (image -1, mask 0), then
# bilinear (align_corners=False) / nearest-exact resizing of the whole field of view to SIZE x SIZE.
SIZE = 128
NORM_PERCENTILES = (1, 99)
# Decision 18 Dec 2026 (before freezing): on CMRxRecon the whole field of view leaves the heart only ~20-25 px
# wide at 128 x 128, so after normalisation (over the whole volume, as the thesis) each volume is cropped to a
# square centred on the bounding box of all its mask labels (all slices), side = CROP_FACTOR x the larger box
# side (at least CROP_MIN_PX), padded with -1 / 0 where it runs off the image, then resized to SIZE as above.
CROP_AROUND_HEART = True
CROP_FACTOR, CROP_MIN_PX = 2.5, 48

# Label values in the released NIfTI masks -> internal names.
# Script 01 checks this against the anatomy (myocardium surrounds LV) and stops if it disagrees.
LABEL_MAP = {1: "LV", 2: "MYO", 3: "RV"}
# Internal convention (ACDC order): 0 background, 1 RV, 2 MYO, 3 LV
INTERNAL = {"RV": 1, "MYO": 2, "LV": 3}

# Decision 18 Dec 2026: RV blood takes each subject's LV-blood T1, T2 and PD in the physics term (and H0).
# The measured RV relative PD (median 1.23) reflects receive-coil sensitivity, not tissue; measured RV values
# stay in tissue_params.csv for reporting.
RV_USES_LV_BLOOD = True

# ---------------------------------------------------------------- acquisition (cine SAX, Table 1)
CINE_TR_MS, CINE_TE_MS, CINE_FLIP_DEG = 3.6, 1.6, 44.0
T2PREP_MS_DEFAULT = (0.0, 35.0, 55.0)   # used only if the CSV cannot be read

# ---------------------------------------------------------------- parameter fitting
MIN_REGION_PIXELS = 8
ERODE_PIXELS = 1
T1_R2_MIN, T2_R2_MIN = 0.90, 0.95
T1_RANGE_MS, T2_RANGE_MS = (400.0, 3000.0), (20.0, 400.0)

# ---------------------------------------------------------------- physics term (thesis 3.5.2)
# Targets follow the thesis training code (calibration.py / signal_prior.py): target = b + (1 - b) * a * v,
# with offset b in OFFSETS, amplitude a in linspace(0.2, 1.0, 33) and v the max-normalised tissue vector.
# Assumed table: three paired regimes x TR {3,4,5} ms x flip {30,45,60} deg, TE = TR/2
ASSUMED_BLOOD = [(1.4, 0.12, 1.0), (1.6, 0.15, 1.0), (1.8, 0.18, 1.0)]   # (T1 s, T2 s, PD)
ASSUMED_MYO = [(1.0, 0.04, 0.85), (1.2, 0.05, 0.85), (1.4, 0.06, 0.85)]
ASSUMED_TR_MS = (3.0, 4.0, 5.0)
ASSUMED_FLIP_DEG = (30.0, 45.0, 60.0)
OFFSETS = (0.0, 0.05, 0.10)
N_AMPLITUDES, AMP_RANGE = 33, (0.2, 1.0)
PHYS_COEF = 0.1             # total loss = denoise + PHYS_COEF * F / PHYS_SCALE**2
PHYS_SCALE = 0.1
ALPHA_BAR_MIN = 0.5
# Soft-minimum temperature of thesis Eq. 3.7. The thesis code (calibrate_acdc_contrast.py, which reproduces
# the Section 3.5.2 mismatch) uses F = -2*SIGMA**2*[logsumexp(-E/(2*SIGMA**2)) - log J] with SIGMA = 0.05,
# so TAU = 2*SIGMA**2 = 0.005.
SIGMA = 0.05
TAU = 2 * SIGMA ** 2
SHUFFLE_SEED = SPLIT_SEED + 1   # derangement for arm D

# ---------------------------------------------------------------- generator
GEN_ARMS = ["A_none", "B_assumed", "C_measured", "D_shuffled", "E_wrong_tissue"]
GEN_SEEDS = [42, 43, 44]
GEN_BASE = 64
T_STEPS, BETA_RANGE = 1000, (1e-4, 0.02)
GEN_UPDATES, GEN_BATCH, GEN_LR = 3000, 16, 1e-3
GEN_EVAL_EVERY = 250
DDIM_STEPS, DRAW_SEEDS = 50, (1701, 1702)
FIXED_NOISE_SEED = 777

# ---------------------------------------------------------------- segmenters
SCORER_SEED = 2026
SEG_SEEDS = [42, 43, 44]
SEG_ARMS = ["real_only", "real+A_none", "real+B_assumed", "real+C_measured", "real+D_shuffled"]
SEG_BASE, SEG_UPDATES, SEG_BATCH, SEG_LR = 32, 3000, 16, 3e-4
SEG_EVAL_EVERY = 250
SYNTH_FRACTION = 0.5

# ---------------------------------------------------------------- statistics
N_BOOT = 10000
BOOT_SEED = 20261218
N_SIGNFLIP_MC = 200000      # used when n > 20 (H0); n <= 20 is exact

# ---------------------------------------------------------------- smoke test overrides
SMOKE = os.environ.get("CMRX_SMOKE", "0") == "1"
if SMOKE:
    DRIVE_ROOT = os.environ.get("CMRX_ROOT", "/content/cmrx_smoke")
    DATA_ROOT = os.path.join(DRIVE_ROOT, "data")
    WORK = os.path.join(DRIVE_ROOT, "work")
    PROTOCOL_PDF = os.path.join(DRIVE_ROOT, "protocol.pdf")
    GEN_SEEDS, SEG_SEEDS = [42, 43], [42, 43]
    GEN_BASE, SEG_BASE = 16, 8
    GEN_UPDATES, SEG_UPDATES, GEN_EVAL_EVERY, SEG_EVAL_EVERY = 40, 40, 20, 20
    DDIM_STEPS, N_BOOT, N_SIGNFLIP_MC = 5, 500, 5000
    N_TEST, N_DEV, MIN_SUBJECTS = 6, 6, 20
