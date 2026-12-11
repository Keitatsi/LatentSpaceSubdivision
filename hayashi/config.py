"""Shared settings for the IBM + POD--Galerkin ROM project.

The numerical constants are copied from the working monolithic scripts.  The
project scripts only reorganize execution and I/O:

    01: solve and save FOM once
    02: build POD basis and Galerkin operators
    03: solve ROM only
    04: render saved FOM/ROM data
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

FOM_DATASET_PATH = DATA_DIR / "fom_dataset.npz"
POD_BASIS_PATH = DATA_DIR / "pod_basis.npz"
GALERKIN_OPERATORS_PATH = DATA_DIR / "galerkin_operators.npz"
ROM_TRAJECTORY_TEMPLATE = DATA_DIR / "rom_trajectory_r{rank}.npz"

FOM_GIF_PATH = OUTPUTS_DIR / "fom_vorticity.gif"
ROM_GIF_TEMPLATE = OUTPUTS_DIR / "rom_vorticity_r{rank}.gif"
COMPARE_GIF_TEMPLATE = OUTPUTS_DIR / "compare_fom_rom_r{rank}.gif"
SMOKE_DATA_TEMPLATE = DATA_DIR / "smoke_{velocity_source}_r{rank}.npz"
SMOKE_GIF_TEMPLATE = OUTPUTS_DIR / "smoke_{velocity_source}_r{rank}.gif"

# ============================================================
# Grid / state size
# ============================================================
NY = 80
NX = 200
DX = 1.0
DY = 1.0
DXDY = DX * DY
N_GRID = NY * NX
N_STATE = 2 * N_GRID

# ============================================================
# Cylinder and motion
# ============================================================
RADIUS = 10.0
XC0 = 50.0
YC0 = 40.0

MOVE_CYLINDER = True

# General 2D rigid-body motion.  There is no separate motion-mode switch.
# The body state is always
#     q(t)     = (Xc(t), Yc(t), theta(t)),
#     q_dot(t) = (dXc/dt, dYc/dt, omega(t)).
# Up/down, left/right, diagonal, rotation-only, and translation+rotation are
# obtained by setting the corresponding amplitudes to zero or nonzero.
#
# The default below preserves the original experiment: vertical translation only.
MOTION_AMPLITUDE = 8.0  # kept for backward compatibility; used as default Y amplitude
MOTION_AMPLITUDE_X = 0.0
MOTION_AMPLITUDE_Y = MOTION_AMPLITUDE
MOTION_PERIOD = 1200.0
MOTION_PHASE_X = 0.0
MOTION_PHASE_Y = 0.0

# Rotation is sinusoidal: theta(t)=ROTATION_AMPLITUDE*sin(2*pi*t/ROTATION_PERIOD+ROTATION_PHASE).
# For a circular cylinder theta does not change the mask, but omega=theta_dot
# changes the no-slip target velocity inside the body.  The default is zero so
# the original vertical-translation experiment is unchanged.
ROTATION_AMPLITUDE = 0.0  # radians
ROTATION_PERIOD = MOTION_PERIOD
ROTATION_PHASE = 0.0

# ============================================================
# Flow / time stepping
# ============================================================
U_IN = 0.10
NU = 0.02
DIAMETER = 2.0 * RADIUS
RE = U_IN * DIAMETER / NU
DT = 0.5
ETA = 0.10
IBM_TIME_INTEGRATION = "semi_implicit"  # "explicit" or "semi_implicit"
ADVECTION_SCHEME = "central"            # "central" or "upwind"
N_POISSON = 200

# ============================================================
# Original FOM animation settings
# ============================================================
N_FRAMES = 250
STEPS_PER_FRAME = 100
FPS = 25
DPI = 120
SAVE_FOM_GIF = True

# ============================================================
# POD snapshot settings
# ============================================================
COLLECT_SNAPSHOTS = True
SNAPSHOT_START_STEP = 10000
SNAPSHOT_END_STEP = 20000
MAX_SNAPSHOTS = 200
POD_RANK = 50

# ============================================================
# ROM / comparison settings from the working ROM GIF script
# ============================================================
ROM_RANK = 20
ROM_N_FRAMES = 150
ROM_STEPS_PER_FRAME = 100
ROM_START_STEP = SNAPSHOT_START_STEP
ROM_INTEGRATOR = "semi_implicit_ibm"  # "semi_implicit_ibm" or "explicit_euler"
SAVE_ROM_GIF = True

# ============================================================
# ROM IBM term acceleration
# ============================================================
# 2D xy-lookup: unified lookup for a circular cylinder with arbitrary
# translation in x-y and optional self-rotation.  For a circular cylinder,
# theta does not change chi, so (Xc,Yc) is sufficient; omega is handled by
# the precomputed h_chi_rot(Xc,Yc) vector.  This single lookup also covers
# the original pure vertical motion as a special case.
USE_IBM_XY_LOOKUP = True
IBM_X_LOOKUP_POINTS = 201
IBM_Y_LOOKUP_POINTS_2D = 201
IBM_XY_LOOKUP_MARGIN = 2.0

# Legacy 1D y-lookup kept only for old benchmarks.  It is disabled by default
# because the unified xy-lookup handles all circular-cylinder rigid motions.
USE_IBM_Y_LOOKUP = False
IBM_Y_LOOKUP_POINTS = 201
IBM_Y_LOOKUP_MARGIN = 2.0

# ============================================================
# Smoke / passive scalar settings
# ============================================================
# Step 5 solves
#   d rho / dt + u · grad rho = kappa Lap rho + S(x,t)
# using saved FOM or ROM velocity frames.  The velocity is held fixed between
# two saved frames while rho is advanced with the same DT as the flow solver.
SMOKE_VELOCITY_SOURCE = "rom"       # "rom" or "fom"
SMOKE_KAPPA = 2.0e-3
SMOKE_ADVECTION_SCHEME = "upwind"   # "upwind" or "central"
SMOKE_SAVE_GIF = True
SMOKE_CMAP = "inferno"
SMOKE_CLIM_MODE = "percentile"      # "percentile", "auto", or "fixed"
SMOKE_VMIN_PERCENTILE = 5.0
SMOKE_VMAX_PERCENTILE = 99.0
SMOKE_VMIN_FIXED = 0.0
SMOKE_VMAX_FIXED = 1.0
SMOKE_FPS = 20
SMOKE_ANIMATION_INTERVAL = 30
SMOKE_TITLE_USE_SAVED_TIME = True
SMOKE_TITLE_DT = DT
SMOKE_RHO_MAX = None                 # set a float such as 1.0 to cap density
SMOKE_CLIP_DENSITY = True
SMOKE_MASK_SOLID = True

# Gaussian smoke source S(x,t).  Set SMOKE_SOURCE_MODE="none" to disable it.
SMOKE_SOURCE_MODE = "gaussian"      # "gaussian" or "none"
SMOKE_SOURCE_STRENGTH = 2.0e-3
SMOKE_SOURCE_X = 12.0
SMOKE_SOURCE_Y = YC0
SMOKE_SOURCE_SIGMA_X = 4.0
SMOKE_SOURCE_SIGMA_Y = 10.0
SMOKE_SOURCE_FOLLOWS_BODY_Y = False

# ============================================================
# Visualization
# ============================================================
CMAP = "seismic"
MASK_ALPHA = 0.85
VORTICITY_SCALE_MODE = "fixed"      # for FOM-only rendering: "fixed" or "auto"
CLIM_MODE = "global_auto"           # for ROM/comparison: "auto_per_frame", "global_auto", "fixed"
VORT_ABS_FIXED = 0.08
VORT_AUTO_PERCENTILE = 99.5
VORT_AUTO_MIN = 0.025
VORT_AUTO_MAX = 0.30

# ============================================================
# Initial perturbation
# ============================================================
ADD_INITIAL_PERTURBATION = True
PERTURBATION_AMPLITUDE = 1.0e-4
RANDOM_SEED = 1

# ============================================================
# Timing / benchmarking
# ============================================================
# Measure pure time-stepping cost only.  GIF rendering, npz I/O, vorticity
# computation for saved frames, and POD/ROM reconstruction for output are not
# included in the step-time averages.
ENABLE_TIMING = True
TIMING_WARMUP_STEPS = 10

# ============================================================
# Logging
# ============================================================
PRINT_EVERY_FOM_STEP = 2000
PRINT_EVERY_FRAME = 20
