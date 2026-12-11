"""POD--Galerkin ROM solver that does not call the FOM step()."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hayashi import config as cfg
from hayashi.core import body
from hayashi.core.backend import array_module, synced_time
from hayashi.core.numerics import compute_vorticity
from hayashi.core.pod import flatten_velocity, reconstruct_from_pod


class PODData:
    """Container for POD basis and Galerkin operators."""

    def __init__(
        self,
        pod_basis_path: Path = cfg.POD_BASIS_PATH,
        galerkin_path: Path = cfg.GALERKIN_OPERATORS_PATH,
        rank: int | None = None,
        *, xp=np,
    ):
        if not pod_basis_path.exists():
            raise FileNotFoundError(f"Cannot find POD basis: {pod_basis_path}")
        if not galerkin_path.exists():
            raise FileNotFoundError(f"Cannot find Galerkin operators: {galerkin_path}")

        self.xp = xp
        with np.load(pod_basis_path) as z_pod, np.load(galerkin_path) as z_gal:
            self.mean = xp.asarray(z_pod["mean"], dtype=xp.float64)
            self.Phi = xp.asarray(z_pod["Phi"], dtype=xp.float64)
            self.singular_values = xp.asarray(z_pod["singular_values"], dtype=xp.float64)
            self.coeffs = xp.asarray(z_pod["coeffs"], dtype=xp.float64) if "coeffs" in z_pod.files else None
            self.loaded_b = xp.asarray(z_gal["b"], dtype=xp.float64)
            self.loaded_A = xp.asarray(z_gal["A"], dtype=xp.float64)
            self.loaded_N = xp.asarray(z_gal["N"], dtype=xp.float64)

            self.NY = int(z_pod["NY"])
            self.NX = int(z_pod["NX"])
            self.DX = float(z_pod["DX"])
            self.DY = float(z_pod["DY"])
            self.DT = float(z_pod["DT"])
            self.ETA = float(z_pod["ETA"])
            self.NU = float(z_pod["NU"])
            self.U_IN = float(z_pod["U_IN"])
        self.DXDY = self.DX * self.DY
        self.N_GRID = self.NY * self.NX
        self.N_STATE = 2 * self.N_GRID

        if self.mean.shape != (self.N_STATE,):
            raise ValueError(f"mean shape mismatch: {self.mean.shape}")
        if self.Phi.shape[0] != self.N_STATE:
            raise ValueError(f"Phi first dimension mismatch: {self.Phi.shape}")

        full_rank = self.Phi.shape[1]
        if rank is None:
            self.r = full_rank
        else:
            self.r = min(int(rank), full_rank)
            if self.r <= 0:
                raise ValueError("ROM rank must be positive")

        self.Phi = self.Phi[:, : self.r]
        if self.coeffs is not None:
            self.coeffs = self.coeffs[: self.r, :]
        self.b = self.loaded_b[: self.r]
        self.A = self.loaded_A[: self.r, : self.r]
        self.N = self.loaded_N[: self.r, : self.r, : self.r]
        self.identity = xp.eye(self.r, dtype=xp.float64)

        self.Phi_x_flat = self.Phi[: self.N_GRID, :]
        self.Phi_y_flat = self.Phi[self.N_GRID :, :]
        self.ubar_x_flat = self.mean[: self.N_GRID]
        self.ubar_y_flat = self.mean[self.N_GRID :]
        self.ubar_x = self.ubar_x_flat.reshape(self.NY, self.NX)
        self.ubar_y = self.ubar_y_flat.reshape(self.NY, self.NX)

        # Unified circular-cylinder lookup.  This handles the original vertical
        # motion and all x-y translations with optional self-rotation.
        self.ibm_xy_lookup = None
        self.ibm_xy_lookup_build_sec = 0.0
        self.ibm_xy_lookup_requested = bool(getattr(cfg, "USE_IBM_XY_LOOKUP", False))
        self.ibm_xy_lookup_enabled = self.ibm_xy_lookup_requested

        # Legacy 1D y-lookup is kept only for old benchmarks and is not selected
        # automatically by motion type.  The recommended path is xy-lookup.
        self.ibm_y_lookup = None
        self.ibm_y_lookup_build_sec = 0.0
        self.ibm_y_lookup_requested = bool(getattr(cfg, "USE_IBM_Y_LOOKUP", False))
        self.ibm_y_lookup_enabled = (
            self.ibm_y_lookup_requested and not self.ibm_xy_lookup_enabled and body.is_pure_vertical_translation()
        )

        if self.ibm_xy_lookup_enabled:
            tic = synced_time(xp)
            self.ibm_xy_lookup = build_ibm_xy_lookup_table(self)
            self.ibm_xy_lookup_build_sec = synced_time(xp) - tic
        elif self.ibm_y_lookup_enabled:
            tic = synced_time(xp)
            self.ibm_y_lookup = build_ibm_y_lookup_table(self)
            self.ibm_y_lookup_build_sec = synced_time(xp) - tic

    def split_vec(self, vec: np.ndarray):
        ux = vec[: self.N_GRID].reshape(self.NY, self.NX)
        uy = vec[self.N_GRID :].reshape(self.NY, self.NX)
        return ux, uy

    def flatten_velocity(self, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        return self.xp.concatenate([ux.ravel(), uy.ravel()])

    def reconstruct(self, a: np.ndarray):
        vec = self.mean + self.Phi.dot(a)
        return self.split_vec(vec)

    def project(self, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        vec = self.flatten_velocity(ux, uy)
        return self.Phi.T.dot(self.DXDY * (vec - self.mean))

    def check_orthonormality(self) -> float:
        gram = self.DXDY * self.Phi.T.dot(self.Phi)
        return float(self.xp.linalg.norm(gram - self.identity))


def _metadata(rank: int) -> str:
    data: dict[str, Any] = {
        "rank": rank,
        "ROM_INTEGRATOR": cfg.ROM_INTEGRATOR,
        "ROM_N_FRAMES": cfg.ROM_N_FRAMES,
        "ROM_STEPS_PER_FRAME": cfg.ROM_STEPS_PER_FRAME,
        "ROM_START_STEP": cfg.ROM_START_STEP,
        "MOTION_DESCRIPTION": body.motion_description(),
        "USE_IBM_Y_LOOKUP": getattr(cfg, "USE_IBM_Y_LOOKUP", False),
        "IBM_Y_LOOKUP_POINTS": getattr(cfg, "IBM_Y_LOOKUP_POINTS", None),
        "IBM_Y_LOOKUP_MARGIN": getattr(cfg, "IBM_Y_LOOKUP_MARGIN", None),
        "USE_IBM_XY_LOOKUP": getattr(cfg, "USE_IBM_XY_LOOKUP", False),
        "IBM_X_LOOKUP_POINTS": getattr(cfg, "IBM_X_LOOKUP_POINTS", None),
        "IBM_Y_LOOKUP_POINTS_2D": getattr(cfg, "IBM_Y_LOOKUP_POINTS_2D", None),
        "IBM_XY_LOOKUP_MARGIN": getattr(cfg, "IBM_XY_LOOKUP_MARGIN", None),
        "DT": cfg.DT,
        "ETA": cfg.ETA,
        "NU": cfg.NU,
        "ENABLE_TIMING": getattr(cfg, "ENABLE_TIMING", True),
        "TIMING_WARMUP_STEPS": getattr(cfg, "TIMING_WARMUP_STEPS", 0),
    }
    return json.dumps(data, indent=2)


def _compute_mask_dependent_ibm_terms(
    pod: PODData,
    chi: np.ndarray,
    xc: float | None = None,
    yc: float | None = None,
):
    """
    Compute reduced IBM terms that depend on the current body mask/location.

        M_chi_ij = <phi_i, chi phi_j>
        c_chi_i  = <phi_i, chi u_bar>
        h_x_i    = <phi_i,x, chi>
        h_y_i    = <phi_i,y, chi>
        h_rot_i  = <phi_i, chi (-[y-yc], [x-xc])>

    The body-velocity projection is then

        g_chi = vxc * h_x + vyc * h_y + omega * h_rot.

    For pure translation the last term is zero.  For a circular cylinder the
    mask is independent of theta, but the rotational no-slip target velocity is
    still represented by h_rot.
    """
    xp = pod.xp
    solid_idx = xp.flatnonzero(chi.ravel() > 0.5)
    r = pod.r
    if solid_idx.size == 0:
        return xp.zeros((r, r)), xp.zeros(r), xp.zeros(r), xp.zeros(r), xp.zeros(r)

    Phix = pod.Phi_x_flat[solid_idx, :]
    Phiy = pod.Phi_y_flat[solid_idx, :]

    M_chi = pod.DXDY * (Phix.T.dot(Phix) + Phiy.T.dot(Phiy))
    c_chi = pod.DXDY * (
        Phix.T.dot(pod.ubar_x_flat[solid_idx])
        + Phiy.T.dot(pod.ubar_y_flat[solid_idx])
    )

    ones = xp.ones(solid_idx.size, dtype=xp.float64)
    h_chi_x = pod.DXDY * Phix.T.dot(ones)
    h_chi_y = pod.DXDY * Phiy.T.dot(ones)

    if xc is None or yc is None:
        h_chi_rot = xp.zeros(r, dtype=xp.float64)
    else:
        grid_x, grid_y = body.grid(xp)
        x_rel = grid_x.ravel()[solid_idx] - float(xc)
        y_rel = grid_y.ravel()[solid_idx] - float(yc)
        h_chi_rot = pod.DXDY * (Phix.T.dot(-y_rel) + Phiy.T.dot(x_rel))

    return M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot


def _build_batched_ibm_terms(pod: PODData, x_values, y_values):
    """Sum reduced IBM terms for batches of circular-cylinder centers on CUDA."""
    xp, r = pod.xp, pod.r
    # Only grid points covered by the cylinder's bounding rectangle can contribute.
    radius = cfg.RADIUS
    x, y = body.X.ravel(), body.Y.ravel()
    ix = xp.asarray(np.flatnonzero((x >= x_values.min() - radius) & (x <= x_values.max() + radius)
                                   & (y >= y_values.min() - radius) & (y <= y_values.max() + radius)))
    grid_x, grid_y = body.grid(xp)
    x, y = grid_x.ravel()[ix], grid_y.ravel()[ix]
    phi_x, phi_y = pod.Phi_x_flat[ix], pod.Phi_y_flat[ix]
    matrix = phi_x[:, :, None] * phi_x[:, None, :] + phi_y[:, :, None] * phi_y[:, None, :]
    mean = phi_x * pod.ubar_x_flat[ix, None] + phi_y * pod.ubar_y_flat[ix, None]
    rotation = -y[:, None] * phi_x + x[:, None] * phi_y
    features = xp.concatenate((matrix.reshape(ix.size, r * r), mean, phi_x, phi_y, rotation), axis=1)

    centers_x = xp.broadcast_to(xp.asarray(x_values)[:, None], (x_values.size, y_values.size)).ravel()
    centers_y = xp.broadcast_to(xp.asarray(y_values)[None, :], (x_values.size, y_values.size)).ravel()
    table = xp.empty((centers_x.size, r * r + 4 * r), dtype=xp.float64)
    for begin in range(0, centers_x.size, 128):
        batch = slice(begin, begin + 128)
        xc, yc = centers_x[batch, None], centers_y[batch, None]
        inside = (x - xc)**2 + (y - yc)**2 <= radius**2
        table[batch] = pod.DXDY * inside.astype(xp.float64).dot(features)
    mass = table[:, :r * r]
    c, hx, hy, hrot = xp.split(table[:, r * r:], 4, axis=1)
    hrot += centers_y[:, None] * hx - centers_x[:, None] * hy
    shape = (x_values.size, y_values.size)
    return dict(M_chi=mass.reshape(*shape, r, r), c_chi=c.reshape(*shape, r),
                h_chi_x=hx.reshape(*shape, r), h_chi_y=hy.reshape(*shape, r), h_chi_rot=hrot.reshape(*shape, r))


def build_ibm_y_lookup_table(pod: PODData) -> dict[str, np.ndarray]:
    """
    Precompute M_chi(yc), c_chi(yc), h_x(yc), and h_y(yc) on a 1D table.

    This legacy acceleration is valid only when the unified motion parameters
    reduce to pure vertical translation.  The recommended path is the unified
    circular-cylinder xy-lookup, which also covers vertical motion.
    """
    n_points = int(getattr(cfg, "IBM_Y_LOOKUP_POINTS", 201))
    if n_points < 2:
        raise ValueError("IBM_Y_LOOKUP_POINTS must be at least 2.")

    amplitude = abs(float(getattr(cfg, "MOTION_AMPLITUDE_Y", cfg.MOTION_AMPLITUDE))) if cfg.MOVE_CYLINDER else 0.0
    margin = float(getattr(cfg, "IBM_Y_LOOKUP_MARGIN", 0.0))
    y_min = float(cfg.YC0) - amplitude - margin
    y_max = float(cfg.YC0) + amplitude + margin

    # Keep the table inside the computational grid.  If the cylinder is close to
    # the boundary, compute_mask still handles partial bodies naturally.
    y_grid_min = 0.0
    y_grid_max = (cfg.NY - 1) * cfg.DY
    y_min = max(y_grid_min, y_min)
    y_max = min(y_grid_max, y_max)
    if not y_max > y_min:
        raise ValueError("Invalid IBM y-lookup range. Check YC0, MOTION_AMPLITUDE_Y, and margin.")

    y_values = np.linspace(y_min, y_max, n_points, dtype=np.float64)
    if pod.xp is not np:
        tables = _build_batched_ibm_terms(pod, np.asarray([cfg.XC0]), y_values)
        return dict(y_values=y_values, **{name: values[0] for name, values in tables.items()})
    M_table = np.empty((n_points, pod.r, pod.r), dtype=np.float64)
    c_table = np.empty((n_points, pod.r), dtype=np.float64)
    h_x_table = np.empty((n_points, pod.r), dtype=np.float64)
    h_y_table = np.empty((n_points, pod.r), dtype=np.float64)
    h_rot_table = np.empty((n_points, pod.r), dtype=np.float64)

    for k, yc in enumerate(y_values):
        chi = body.compute_mask(cfg.XC0, float(yc), 0.0)
        M_table[k], c_table[k], h_x_table[k], h_y_table[k], h_rot_table[k] = (
            _compute_mask_dependent_ibm_terms(pod, chi, cfg.XC0, float(yc))
        )

    return {
        "y_values": y_values,
        "M_chi": M_table,
        "c_chi": c_table,
        "h_chi_x": h_x_table,
        "h_chi_y": h_y_table,
        "h_chi_rot": h_rot_table,
    }


def _interpolate_ibm_y_lookup(table: dict[str, np.ndarray], yc: float):
    """Linearly interpolate the precomputed reduced IBM table at yc."""
    y_values = table["y_values"]
    n = y_values.size

    if yc <= y_values[0]:
        k = 0
        alpha = 0.0
    elif yc >= y_values[-1]:
        k = n - 2
        alpha = 1.0
    else:
        # y_values is generated by linspace, hence uniform up to roundoff.
        dy = y_values[1] - y_values[0]
        pos = (yc - y_values[0]) / dy
        k = int(np.floor(pos))
        if k >= n - 1:
            k = n - 2
            alpha = 1.0
        else:
            alpha = float(pos - k)

    beta = 1.0 - alpha
    M_chi = beta * table["M_chi"][k] + alpha * table["M_chi"][k + 1]
    c_chi = beta * table["c_chi"][k] + alpha * table["c_chi"][k + 1]
    h_chi_x = beta * table["h_chi_x"][k] + alpha * table["h_chi_x"][k + 1]
    h_chi_y = beta * table["h_chi_y"][k] + alpha * table["h_chi_y"][k + 1]
    if "h_chi_rot" in table:
        h_chi_rot = beta * table["h_chi_rot"][k] + alpha * table["h_chi_rot"][k + 1]
    else:
        h_chi_rot = array_module(h_chi_x).zeros_like(h_chi_x)

    return M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot


def _motion_lookup_half_widths() -> tuple[float, float]:
    """Return x/y half-widths required by the unified center trajectory."""
    if not bool(getattr(cfg, "MOVE_CYLINDER", True)):
        return 0.0, 0.0

    ax = abs(float(getattr(cfg, "MOTION_AMPLITUDE_X", 0.0)))
    ay = abs(float(getattr(cfg, "MOTION_AMPLITUDE_Y", getattr(cfg, "MOTION_AMPLITUDE", 0.0))))
    return ax, ay


def _clipped_lookup_axis(
    center: float,
    half_width: float,
    margin: float,
    grid_min: float,
    grid_max: float,
    spacing: float,
    n_points: int,
    axis_name: str,
) -> np.ndarray:
    """Create a uniformly spaced lookup axis covering center +/- half_width."""
    if n_points < 2:
        raise ValueError(f"{axis_name} lookup points must be at least 2.")

    span = float(half_width) + float(margin)
    # For rotation-only/fixed-center cases, a tiny interval around the center is
    # enough to make bilinear interpolation well-defined.  This avoids a
    # zero-length table when both translation amplitude and margin are zero.
    if span <= 0.0:
        span = 0.5 * float(spacing)

    lo = max(float(grid_min), float(center) - span)
    hi = min(float(grid_max), float(center) + span)

    if not hi > lo:
        # Last-resort clipping for a center close to the domain boundary.
        lo = max(float(grid_min), float(center) - 0.5 * float(spacing))
        hi = min(float(grid_max), float(center) + 0.5 * float(spacing))
    if not hi > lo:
        raise ValueError(
            f"Invalid IBM {axis_name}-lookup range. Check the body center, amplitude, and margin."
        )

    return np.linspace(lo, hi, int(n_points), dtype=np.float64)


def build_ibm_xy_lookup_table(pod: PODData) -> dict[str, np.ndarray]:
    """
    Precompute circular-cylinder IBM ROM terms on a 2D (xc,yc) table.

    This table generalizes the original y-lookup.  It is valid for a circular
    cylinder because chi(x;xc,yc,theta)=chi(x;xc,yc); self-rotation is still
    included through h_chi_rot(xc,yc), which is later multiplied by omega.

    The stored quantities correspond to

        M_chi(xc,yc) = <Phi, chi Phi>,
        c_chi(xc,yc) = <Phi, chi u_bar>,
        h_chi_x       = <phi_x, chi>,
        h_chi_y       = <phi_y, chi>,
        h_chi_rot     = <Phi, chi (-(y-yc), x-xc)>.

    Online, g_chi = vxc*h_chi_x + vyc*h_chi_y + omega*h_chi_rot.
    """
    n_x = int(getattr(cfg, "IBM_X_LOOKUP_POINTS", 41))
    n_y = int(getattr(cfg, "IBM_Y_LOOKUP_POINTS_2D", 41))
    margin = float(getattr(cfg, "IBM_XY_LOOKUP_MARGIN", 0.0))
    ax, ay = _motion_lookup_half_widths()

    x_values = _clipped_lookup_axis(
        center=float(cfg.XC0),
        half_width=ax,
        margin=margin,
        grid_min=0.0,
        grid_max=(cfg.NX - 1) * cfg.DX,
        spacing=cfg.DX,
        n_points=n_x,
        axis_name="x",
    )
    y_values = _clipped_lookup_axis(
        center=float(cfg.YC0),
        half_width=ay,
        margin=margin,
        grid_min=0.0,
        grid_max=(cfg.NY - 1) * cfg.DY,
        spacing=cfg.DY,
        n_points=n_y,
        axis_name="y",
    )

    if pod.xp is not np:
        return dict(x_values=x_values, y_values=y_values, **_build_batched_ibm_terms(pod, x_values, y_values))

    M_table = np.empty((n_x, n_y, pod.r, pod.r), dtype=np.float64)
    c_table = np.empty((n_x, n_y, pod.r), dtype=np.float64)
    h_x_table = np.empty((n_x, n_y, pod.r), dtype=np.float64)
    h_y_table = np.empty((n_x, n_y, pod.r), dtype=np.float64)
    h_rot_table = np.empty((n_x, n_y, pod.r), dtype=np.float64)

    for i, xc in enumerate(x_values):
        for j, yc in enumerate(y_values):
            chi = body.compute_mask(float(xc), float(yc), 0.0)
            M_table[i, j], c_table[i, j], h_x_table[i, j], h_y_table[i, j], h_rot_table[i, j] = (
                _compute_mask_dependent_ibm_terms(pod, chi, float(xc), float(yc))
            )

    return {
        "x_values": x_values,
        "y_values": y_values,
        "M_chi": M_table,
        "c_chi": c_table,
        "h_chi_x": h_x_table,
        "h_chi_y": h_y_table,
        "h_chi_rot": h_rot_table,
    }


def _axis_bracket(values: np.ndarray, value: float) -> tuple[int, float]:
    """Return lower index k and interpolation weight alpha in [0,1]."""
    n = values.size
    if n < 2:
        raise ValueError("Lookup axis must contain at least two points.")

    if value <= values[0]:
        return 0, 0.0
    if value >= values[-1]:
        return n - 2, 1.0

    # Lookup axes are generated by linspace, so this is faster than searchsorted
    # and robust enough up to roundoff.
    dv = values[1] - values[0]
    pos = (float(value) - values[0]) / dv
    k = int(np.floor(pos))
    if k >= n - 1:
        return n - 2, 1.0
    return k, float(pos - k)


def _bilinear_interpolate(table_values: np.ndarray, i: int, j: int, alpha: float, beta: float):
    """Bilinearly interpolate table_values[i,j,...] over x/y axes."""
    wx0 = 1.0 - alpha
    wx1 = alpha
    wy0 = 1.0 - beta
    wy1 = beta
    return (
        wx0 * wy0 * table_values[i, j]
        + wx1 * wy0 * table_values[i + 1, j]
        + wx0 * wy1 * table_values[i, j + 1]
        + wx1 * wy1 * table_values[i + 1, j + 1]
    )


def _interpolate_ibm_xy_lookup(table: dict[str, np.ndarray], xc: float, yc: float):
    """Bilinearly interpolate the precomputed reduced IBM table at (xc,yc)."""
    x_values = table["x_values"]
    y_values = table["y_values"]
    i, alpha = _axis_bracket(x_values, float(xc))
    j, beta = _axis_bracket(y_values, float(yc))

    M_chi = _bilinear_interpolate(table["M_chi"], i, j, alpha, beta)
    c_chi = _bilinear_interpolate(table["c_chi"], i, j, alpha, beta)
    h_chi_x = _bilinear_interpolate(table["h_chi_x"], i, j, alpha, beta)
    h_chi_y = _bilinear_interpolate(table["h_chi_y"], i, j, alpha, beta)
    h_chi_rot = _bilinear_interpolate(table["h_chi_rot"], i, j, alpha, beta)

    return M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot


def compute_reduced_ibm_terms_exact(pod: PODData, t: float):
    """
    Compute M_chi(q), c_chi(q), g_chi(q,q_dot), chi, and body state exactly.

    This is the original online spatial-sum implementation.  It is kept as a
    reference path and can be selected by setting USE_IBM_Y_LOOKUP = False.
    """
    xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(t)
    chi = body.compute_mask(xc, yc, theta, xp=pod.xp)
    M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot = _compute_mask_dependent_ibm_terms(
        pod, chi, xc, yc
    )
    g_chi = vxc * h_chi_x + vyc * h_chi_y + omega * h_chi_rot
    return M_chi, c_chi, g_chi, chi, (xc, yc, theta, vxc, vyc, omega)


def compute_reduced_ibm_terms(pod: PODData, t: float):
    """
    Compute M_chi, c_chi, g_chi for the ROM IBM forcing.

    Priority is:
      1. unified 2D xy-lookup for circular-cylinder translation/rotation,
      2. optional legacy 1D y-lookup when xy-lookup is disabled,
      3. exact online spatial sums as a reference fallback.

    The 2D lookup stores only position-dependent terms.  The velocity-dependent
    projection is assembled online as

        g_chi = vxc*h_chi_x + vyc*h_chi_y + omega*h_chi_rot.
    """
    xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(t)

    if pod.ibm_xy_lookup is not None:
        M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot = _interpolate_ibm_xy_lookup(
            pod.ibm_xy_lookup, xc, yc
        )
        g_chi = vxc * h_chi_x + vyc * h_chi_y + omega * h_chi_rot
        # chi is intentionally not recomputed here; ROM stepping only needs the
        # reduced matrices/vectors.  Visualization computes chi at saved frames.
        return M_chi, c_chi, g_chi, None, (xc, yc, theta, vxc, vyc, omega)

    if pod.ibm_y_lookup is not None:
        M_chi, c_chi, h_chi_x, h_chi_y, h_chi_rot = _interpolate_ibm_y_lookup(
            pod.ibm_y_lookup, yc
        )
        g_chi = vxc * h_chi_x + vyc * h_chi_y + omega * h_chi_rot
        return M_chi, c_chi, g_chi, None, (xc, yc, theta, vxc, vyc, omega)

    return compute_reduced_ibm_terms_exact(pod, t)

def rom_rhs(a: np.ndarray, pod: PODData, t: float) -> np.ndarray:
    """Exact RHS of da/dt = b + A a + N(a,a) + F_IB,r(q,q_dot,a)."""
    M_chi, c_chi, g_chi, _, _ = compute_reduced_ibm_terms(pod, t)
    quadratic = pod.N.dot(a).dot(a)
    F_ib = (g_chi - c_chi - M_chi.dot(a)) / pod.ETA
    return pod.b + pod.A.dot(a) + quadratic + F_ib


def rom_step(a: np.ndarray, pod: PODData, t: float) -> np.ndarray:
    """Advance ROM one time step.  This function never calls the FOM solver."""
    if cfg.ROM_INTEGRATOR == "explicit_euler":
        return a + pod.DT * rom_rhs(a, pod, t)

    if cfg.ROM_INTEGRATOR == "semi_implicit_ibm":
        M_chi, c_chi, g_chi, _, _ = compute_reduced_ibm_terms(pod, t)
        quadratic = pod.N.dot(a).dot(a)

        a_without_ibm = a + pod.DT * (pod.b + pod.A.dot(a) + quadratic)
        lhs = pod.identity + (pod.DT / pod.ETA) * M_chi
        rhs = a_without_ibm + (pod.DT / pod.ETA) * (g_chi - c_chi)
        return pod.xp.linalg.solve(lhs, rhs)

    raise ValueError("ROM_INTEGRATOR must be 'semi_implicit_ibm' or 'explicit_euler'.")


def run_rom_from_saved_fom(
    fom_dataset_path: Path = cfg.FOM_DATASET_PATH,
    pod_basis_path: Path = cfg.POD_BASIS_PATH,
    galerkin_path: Path = cfg.GALERKIN_OPERATORS_PATH,
    rank: int = cfg.ROM_RANK,
) -> dict[str, np.ndarray | str]:
    """
    Run ROM only, using saved initial FOM state and saved comparison times.

    This replaces the old coupled FOM/ROM simulation.  No FOM step is called.
    """
    if not fom_dataset_path.exists():
        raise FileNotFoundError(f"Cannot find FOM dataset: {fom_dataset_path}")

    fom = np.load(fom_dataset_path)
    pod = PODData(pod_basis_path, galerkin_path, rank)

    print(f"POD rank used: r={pod.r}")
    print(f"Grid: NY={pod.NY}, NX={pod.NX}, N_STATE={pod.N_STATE}")
    print(f"DT={pod.DT}, ETA={pod.ETA}, DT/ETA={pod.DT / pod.ETA:.2f}, NU={pod.NU}")
    print(f"POD orthonormality ||Phi^T W Phi - I||_F = {pod.check_orthonormality():.3e}")
    print(f"ROM integrator: {cfg.ROM_INTEGRATOR}")
    print(f"Cylinder motion: {body.motion_description()}")
    if pod.ibm_xy_lookup is not None:
        x_values = pod.ibm_xy_lookup["x_values"]
        y_values = pod.ibm_xy_lookup["y_values"]
        print(
            "IBM xy-lookup: enabled "
            f"({x_values.size} x {y_values.size} points, "
            f"xc=[{x_values[0]:.2f}, {x_values[-1]:.2f}], "
            f"yc=[{y_values[0]:.2f}, {y_values[-1]:.2f}])"
        )
        print(f"IBM xy-lookup build time: {pod.ibm_xy_lookup_build_sec:.6e} sec (offline/precompute)")
    elif pod.ibm_y_lookup is not None:
        y_values = pod.ibm_y_lookup["y_values"]
        print(
            "IBM y-lookup: enabled legacy mode "
            f"({y_values.size} points, yc=[{y_values[0]:.2f}, {y_values[-1]:.2f}])"
        )
        print(f"IBM y-lookup build time: {pod.ibm_y_lookup_build_sec:.6e} sec (offline/precompute)")
    else:
        if getattr(pod, "ibm_xy_lookup_requested", False):
            print("IBM xy-lookup: requested but not enabled")
        else:
            print("IBM xy-lookup: disabled by config")
        if getattr(pod, "ibm_y_lookup_requested", False):
            print("IBM y-lookup: disabled because xy-lookup has priority or motion is not pure vertical")
        print("IBM reduced terms: using exact online spatial sums")

    u0 = np.asarray(fom["initial_u_at_rom_start"], dtype=np.float64)
    v0 = np.asarray(fom["initial_v_at_rom_start"], dtype=np.float64)
    compare_steps = np.asarray(fom["compare_steps"], dtype=np.int64)
    compare_times = np.asarray(fom["compare_times"], dtype=np.float64)
    current_step = int(np.asarray(fom["rom_start_step"]))
    initial_step = current_step
    t = float(np.asarray(fom["rom_start_time"]))

    a = pod.project(u0, v0)
    print(f"Initial ROM coefficient norm: {np.linalg.norm(a):.6e}")
    print(f"Starting ROM-only simulation at t={t:.2f}, step={current_step}")

    timing_enabled = bool(getattr(cfg, "ENABLE_TIMING", True))
    timing_warmup_steps = max(0, int(getattr(cfg, "TIMING_WARMUP_STEPS", 0)))
    rom_step_time_sec = 0.0
    rom_timed_steps = 0
    rom_advanced_steps = 0

    a_history: list[np.ndarray] = []
    rom_u: list[np.ndarray] = []
    rom_v: list[np.ndarray] = []
    rom_vorticity: list[np.ndarray] = []
    rom_chi: list[np.ndarray] = []
    times: list[float] = []
    steps: list[int] = []
    xc_values: list[float] = []
    yc_values: list[float] = []
    theta_values: list[float] = []
    vxc_values: list[float] = []
    vyc_values: list[float] = []
    omega_values: list[float] = []

    for frame, target_step in enumerate(compare_steps):
        n_steps = int(target_step - current_step)
        if n_steps < 0:
            raise ValueError("compare_steps must be increasing and after rom_start_step")

        for _ in range(n_steps):
            tic = time.perf_counter()
            a = rom_step(a, pod, t)
            elapsed = time.perf_counter() - tic

            rom_advanced_steps += 1
            if timing_enabled and rom_advanced_steps > timing_warmup_steps:
                rom_step_time_sec += elapsed
                rom_timed_steps += 1

            t += pod.DT
            current_step += 1

        ux_rom, uy_rom = pod.reconstruct(a)
        xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(t)
        chi = body.compute_mask(xc, yc, theta)
        vort_rom = compute_vorticity(ux_rom, uy_rom)

        a_history.append(a.copy())
        rom_u.append(ux_rom.copy())
        rom_v.append(uy_rom.copy())
        rom_vorticity.append(vort_rom.astype(np.float32))
        rom_chi.append(chi.astype(np.float32))
        times.append(float(t))
        steps.append(int(current_step))
        xc_values.append(float(xc))
        yc_values.append(float(yc))
        theta_values.append(float(theta))
        vxc_values.append(float(vxc))
        vyc_values.append(float(vyc))
        omega_values.append(float(omega))

        if cfg.PRINT_EVERY_FRAME and frame % cfg.PRINT_EVERY_FRAME == 0:
            finite = np.all(np.isfinite(a))
            print(
                f"  frame={frame:4d}/{len(compare_steps)}, step={current_step:6d}, "
                f"t={t:8.2f}, xc={xc:6.2f}, yc={yc:6.2f}, "
                f"theta={theta:6.3f}, ||a||={np.linalg.norm(a):.3e}, finite={finite}"
            )
            if not finite:
                raise FloatingPointError("ROM coefficients became non-finite.")

    # A small consistency warning; do not alter trajectories based on this.
    if compare_times.size == len(times) and not np.allclose(compare_times, np.asarray(times)):
        print("Warning: ROM saved times differ from FOM comparison times.")

    if rom_timed_steps > 0:
        rom_timestep_avg_sec = rom_step_time_sec / rom_timed_steps
        rom_sec_per_sim_time = rom_timestep_avg_sec / pod.DT
    else:
        rom_timestep_avg_sec = np.nan
        rom_sec_per_sim_time = np.nan

    fom_sec_per_sim_time = np.nan
    speedup_fom_over_rom = np.nan
    if "fom_sec_per_sim_time" in fom.files:
        fom_sec_per_sim_time = float(np.asarray(fom["fom_sec_per_sim_time"]))
        if np.isfinite(fom_sec_per_sim_time) and np.isfinite(rom_sec_per_sim_time) and rom_sec_per_sim_time > 0.0:
            speedup_fom_over_rom = fom_sec_per_sim_time / rom_sec_per_sim_time

    if timing_enabled:
        print("ROM timing: pure coefficient time stepping only")
        print("  Excluded: POD reconstruction, vorticity calculation, mask creation for saved frames, npz I/O")
        print(
            f"  total_advanced_steps={current_step - initial_step}, timed_steps={rom_timed_steps}, "
            f"warmup_skipped={min(timing_warmup_steps, current_step - initial_step)}, "
            f"avg_step={rom_timestep_avg_sec:.6e} sec/step, "
            f"sec_per_sim_time={rom_sec_per_sim_time:.6e} sec/unit-time"
        )
        if np.isfinite(speedup_fom_over_rom):
            print(f"  speedup_vs_saved_FOM={speedup_fom_over_rom:.2f}x based on sec/unit-time")
        else:
            print("  speedup_vs_saved_FOM=not available; rerun 01_run_fom_save_dataset.py with timing enabled")

    return {
        "a_history": np.asarray(a_history),
        "rom_u": np.asarray(rom_u),
        "rom_v": np.asarray(rom_v),
        "rom_vorticity": np.asarray(rom_vorticity),
        "rom_chi": np.asarray(rom_chi),
        "times": np.asarray(times, dtype=np.float64),
        "steps": np.asarray(steps, dtype=np.int64),
        "xc": np.asarray(xc_values, dtype=np.float64),
        "yc": np.asarray(yc_values, dtype=np.float64),
        "theta": np.asarray(theta_values, dtype=np.float64),
        "vxc": np.asarray(vxc_values, dtype=np.float64),
        "vyc": np.asarray(vyc_values, dtype=np.float64),
        "omega": np.asarray(omega_values, dtype=np.float64),
        "rank": np.asarray(rank, dtype=np.int64),
        "rom_total_steps": np.asarray(current_step - initial_step, dtype=np.int64),
        "rom_timed_steps": np.asarray(rom_timed_steps, dtype=np.int64),
        "rom_timing_warmup_steps": np.asarray(timing_warmup_steps, dtype=np.int64),
        "rom_timestep_total_sec": np.asarray(rom_step_time_sec, dtype=np.float64),
        "rom_timestep_avg_sec": np.asarray(rom_timestep_avg_sec, dtype=np.float64),
        "rom_sec_per_sim_time": np.asarray(rom_sec_per_sim_time, dtype=np.float64),
        "rom_ibm_y_lookup_build_sec": np.asarray(pod.ibm_y_lookup_build_sec, dtype=np.float64),
        "rom_ibm_xy_lookup_build_sec": np.asarray(pod.ibm_xy_lookup_build_sec, dtype=np.float64),
        "fom_sec_per_sim_time_for_speedup": np.asarray(fom_sec_per_sim_time, dtype=np.float64),
        "speedup_fom_over_rom_per_sim_time": np.asarray(speedup_fom_over_rom, dtype=np.float64),
        "metadata": _metadata(rank),
    }


def save_rom_trajectory(rank: int = cfg.ROM_RANK) -> dict[str, np.ndarray | str]:
    """Run ROM only and save data/rom_trajectory_r{rank}.npz."""
    out_path = Path(str(cfg.ROM_TRAJECTORY_TEMPLATE).format(rank=rank))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory = run_rom_from_saved_fom(rank=rank)
    np.savez_compressed(out_path, **trajectory)
    print(f"Saved ROM trajectory: {out_path}")
    return trajectory
