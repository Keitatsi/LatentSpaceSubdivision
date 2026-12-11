"""Finite-difference operators, projection, and IBM penalty update."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from hayashi import config as cfg
from hayashi.core.backend import array_module


def apply_boundary_conditions(u: np.ndarray, v: np.ndarray, p: np.ndarray | None = None):
    """
    Velocity boundary conditions:
        left:       inflow, u=U_IN, v=0
        right:      outflow, du/dx=0, dv/dx=0
        top/bottom: free-slip, du/dy=0, v=0

    Pressure boundary conditions, if p is supplied:
        right:      p=0
        left:       dp/dx=0
        top/bottom: dp/dy=0
    """
    u[0, :] = u[1, :]
    u[-1, :] = u[-2, :]
    v[0, :] = 0.0
    v[-1, :] = 0.0

    u[:, 0] = cfg.U_IN
    v[:, 0] = 0.0

    u[:, -1] = u[:, -2]
    v[:, -1] = v[:, -2]

    if p is not None:
        p[:, 0] = p[:, 1]
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, -1] = 0.0

    return u, v, p


def compute_laplacian(f: np.ndarray) -> np.ndarray:
    """Central-difference Laplacian."""
    lap = array_module(f).zeros_like(f)
    lap[..., 1:-1, 1:-1] = (
        (f[..., 1:-1, 2:] - 2.0 * f[..., 1:-1, 1:-1] + f[..., 1:-1, :-2]) / cfg.DX**2
        + (f[..., 2:, 1:-1] - 2.0 * f[..., 1:-1, 1:-1] + f[..., :-2, 1:-1]) / cfg.DY**2
    )
    return lap


def gradient_central(f: np.ndarray):
    """Return df/dx and df/dy using central differences in the interior."""
    xp = array_module(f)
    dfdx = xp.zeros_like(f)
    dfdy = xp.zeros_like(f)

    dfdx[..., :, 1:-1] = (f[..., :, 2:] - f[..., :, :-2]) / (2.0 * cfg.DX)
    dfdx[..., :, 0] = (f[..., :, 1] - f[..., :, 0]) / cfg.DX
    dfdx[..., :, -1] = (f[..., :, -1] - f[..., :, -2]) / cfg.DX

    dfdy[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * cfg.DY)
    dfdy[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / cfg.DY
    dfdy[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / cfg.DY

    return dfdx, dfdy


def advect_field_by_velocity(ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray):
    """Compute (a.grad)b for vector fields a=(ax,ay), b=(bx,by)."""
    dbx_dx, dbx_dy = gradient_central(bx)
    dby_dx, dby_dy = gradient_central(by)
    out_x = ax * dbx_dx + ay * dbx_dy
    out_y = ax * dby_dx + ay * dby_dy
    return out_x, out_y


def compute_advection_central(u: np.ndarray, v: np.ndarray):
    """Compute (u.grad)u with the central bilinear form."""
    return advect_field_by_velocity(u, v, u, v)


def compute_advection_upwind(u: np.ndarray, v: np.ndarray):
    """Compute (u.grad)u with first-order upwind differences."""
    xp = array_module(u)
    dudx = xp.zeros_like(u)
    dudy = xp.zeros_like(u)
    dvdx = xp.zeros_like(v)
    dvdy = xp.zeros_like(v)

    ui = u[:, 1:-1]
    dudx[:, 1:-1] = xp.where(
        ui >= 0.0,
        (u[:, 1:-1] - u[:, :-2]) / cfg.DX,
        (u[:, 2:] - u[:, 1:-1]) / cfg.DX,
    )
    dvdx[:, 1:-1] = xp.where(
        ui >= 0.0,
        (v[:, 1:-1] - v[:, :-2]) / cfg.DX,
        (v[:, 2:] - v[:, 1:-1]) / cfg.DX,
    )

    vi = v[1:-1, :]
    dudy[1:-1, :] = xp.where(
        vi >= 0.0,
        (u[1:-1, :] - u[:-2, :]) / cfg.DY,
        (u[2:, :] - u[1:-1, :]) / cfg.DY,
    )
    dvdy[1:-1, :] = xp.where(
        vi >= 0.0,
        (v[1:-1, :] - v[:-2, :]) / cfg.DY,
        (v[2:, :] - v[1:-1, :]) / cfg.DY,
    )

    adv_u = u * dudx + v * dudy
    adv_v = u * dvdx + v * dvdy
    return adv_u, adv_v


def compute_advection(u: np.ndarray, v: np.ndarray):
    if cfg.ADVECTION_SCHEME == "central":
        return compute_advection_central(u, v)
    if cfg.ADVECTION_SCHEME == "upwind":
        return compute_advection_upwind(u, v)
    raise ValueError("ADVECTION_SCHEME must be 'central' or 'upwind'.")


def compute_divergence(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute div(u,v)."""
    div = array_module(u).zeros_like(u)
    div[..., 1:-1, 1:-1] = (
        (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / (2.0 * cfg.DX)
        + (v[..., 2:, 1:-1] - v[..., :-2, 1:-1]) / (2.0 * cfg.DY)
    )
    return div


def compute_pressure_gradient(p: np.ndarray):
    """Compute grad(p)."""
    return gradient_central(p)


def compute_ibm_force(u: np.ndarray, v: np.ndarray, chi: np.ndarray, ubx: np.ndarray, uby: np.ndarray):
    """Compute f_IB = chi/eta * (u_b - u)."""
    fx = (chi / cfg.ETA) * (ubx - u)
    fy = (chi / cfg.ETA) * (uby - v)
    return fx, fy


def apply_brinkman_penalty_semi_implicit(
    u_without_ibm: np.ndarray,
    v_without_ibm: np.ndarray,
    chi: np.ndarray,
    ubx: np.ndarray,
    uby: np.ndarray,
):
    """Semi-implicit Brinkman update used by the working FOM code."""
    alpha = cfg.DT * chi / cfg.ETA
    u_star = (u_without_ibm + alpha * ubx) / (1.0 + alpha)
    v_star = (v_without_ibm + alpha * uby) / (1.0 + alpha)
    return u_star, v_star


@lru_cache(maxsize=1)
def _jacobi_cuda_kernel(xp):
    # A Neumann boundary cell copies the new value of its adjacent interior cell.
    # Evaluating that same interior stencil here also handles the corners.
    return xp.ElementwiseKernel(
        "raw T pressure, raw T rhs, int32 nx, int32 ny, float64 dx2, float64 dy2, float64 coef",
        "T updated",
        """
        const int row = i / nx;
        const int col = i % nx;
        if (col == nx - 1) {
            updated = 0;
        } else {
            const int y = row == 0 ? 1 : (row == ny - 1 ? ny - 2 : row);
            const int x = col == 0 ? 1 : col;
            const int j = y * nx + x;
            updated = ((pressure[j + 1] + pressure[j - 1]) * dy2
                     + (pressure[j + nx] + pressure[j - nx]) * dx2
                     - rhs[j] * dx2 * dy2) / coef;
        }
        """,
        "hayashi_pressure_jacobi", options=("--fmad=false",),
    )


def pressure_poisson(p: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve Lap p = rhs by Jacobi iteration."""
    dx2 = cfg.DX**2
    dy2 = cfg.DY**2
    coef = 2.0 * (dx2 + dy2)
    xp = array_module(p)
    if xp is not np:
        current = xp.ascontiguousarray(p)
        updated = xp.empty_like(current)
        rhs = xp.ascontiguousarray(rhs)
        ny, nx = p.shape
        jacobi = _jacobi_cuda_kernel(xp)
        for _ in range(cfg.N_POISSON):
            jacobi(current, rhs, nx, ny, dx2, dy2, coef, updated)
            current, updated = updated, current
        if current is not p:
            p[...] = current
        return p

    pn = np.empty_like(p)
    for _ in range(cfg.N_POISSON):
        pn[:, :] = p
        p[1:-1, 1:-1] = (
            (pn[1:-1, 2:] + pn[1:-1, :-2]) * dy2
            + (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx2
            - rhs[1:-1, 1:-1] * dx2 * dy2
        ) / coef

        p[:, 0] = p[:, 1]
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, -1] = 0.0

    return p


def project(u_star: np.ndarray, v_star: np.ndarray, p: np.ndarray):
    """Projection step for incompressibility."""
    rhs = compute_divergence(u_star, v_star) / cfg.DT
    p = pressure_poisson(p, rhs)
    dpdx, dpdy = compute_pressure_gradient(p)

    u_new = u_star - cfg.DT * dpdx
    v_new = v_star - cfg.DT * dpdy

    apply_boundary_conditions(u_new, v_new, p)
    return u_new, v_new, p


def compute_vorticity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    dvdx, _ = gradient_central(v)
    _, dudy = gradient_central(u)
    return dvdx - dudy


def get_vorticity_clim(vort: np.ndarray, chi: np.ndarray):
    if cfg.VORTICITY_SCALE_MODE == "fixed":
        limit = cfg.VORT_ABS_FIXED
    elif cfg.VORTICITY_SCALE_MODE == "auto":
        fluid = chi < 0.5
        abs_vort = np.abs(vort[fluid])
        if abs_vort.size == 0:
            limit = cfg.VORT_ABS_FIXED
        else:
            limit = np.percentile(abs_vort, cfg.VORT_AUTO_PERCENTILE)
            limit = np.clip(limit, cfg.VORT_AUTO_MIN, cfg.VORT_AUTO_MAX)
    else:
        raise ValueError("VORTICITY_SCALE_MODE must be 'fixed' or 'auto'.")
    return -limit, limit
