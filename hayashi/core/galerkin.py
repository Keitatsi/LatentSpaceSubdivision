"""POD--Galerkin operators and reduced IBM ingredients."""

import json

import numpy as np

from hayashi import config as cfg
from hayashi.core.backend import array_module, to_host
from hayashi.core.numerics import compute_laplacian, gradient_central
from hayashi.core.pod import unflatten_velocity, flatten_velocity
from hayashi.core.pod import compute_basis_divergence_stats, compute_pod_basis_from_snapshots


def compute_b_A_N(mean: np.ndarray, Phi: np.ndarray):
    """
    Precompute b, A, N for the pressure-free POD--Galerkin model:

        da_i/dt = b_i + A_ij a_j + N_ijk a_j a_k + F_IB,r,i.

    This keeps the same formula as the working monolithic FOM/POD code.
    """
    xp = array_module(Phi)
    rank = Phi.shape[1]
    ubar, vbar = unflatten_velocity(mean)
    shape = (rank, cfg.NY, cfg.NX)
    modes_x = Phi[:cfg.N_GRID].T.reshape(shape)
    modes_y = Phi[cfg.N_GRID:].T.reshape(shape)
    du_dx, du_dy = gradient_central(ubar)
    dv_dx, dv_dy = gradient_central(vbar)
    dmx_dx, dmx_dy = gradient_central(modes_x)
    dmy_dx, dmy_dy = gradient_central(modes_y)

    rhs_bar_x = -(ubar * du_dx + vbar * du_dy) + cfg.NU * compute_laplacian(ubar)
    rhs_bar_y = -(ubar * dv_dx + vbar * dv_dy) + cfg.NU * compute_laplacian(vbar)
    b = cfg.DXDY * Phi.T.dot(flatten_velocity(rhs_bar_x, rhs_bar_y))

    def project_modes(rhs_x, rhs_y):
        rhs = xp.concatenate((rhs_x.reshape(rank, -1), rhs_y.reshape(rank, -1)), axis=1)
        return cfg.DXDY * Phi.T.dot(rhs.T)

    rhs_x = (-(ubar * dmx_dx + vbar * dmx_dy) - (modes_x * du_dx + modes_y * du_dy)
             + cfg.NU * compute_laplacian(modes_x))
    rhs_y = (-(ubar * dmy_dx + vbar * dmy_dy) - (modes_x * dv_dx + modes_y * dv_dy)
             + cfg.NU * compute_laplacian(modes_y))
    A = project_modes(rhs_x, rhs_y)

    N = xp.empty((rank, rank, rank), dtype=Phi.dtype)
    for j in range(rank):
        adv_x = modes_x[j] * dmx_dx + modes_y[j] * dmx_dy
        adv_y = modes_x[j] * dmy_dx + modes_y[j] * dmy_dy
        N[:, j, :] = project_modes(-adv_x, -adv_y)

    return b, A, N


def compute_rom_ibm_terms(mean: np.ndarray, Phi: np.ndarray, chi: np.ndarray, ubx: np.ndarray, uby: np.ndarray):
    """
    Compute online reduced IBM ingredients for a given q and q_dot.

        F_IB,r(a,q,q_dot) = 1/eta [ g(q,q_dot) - c(q) - M_chi(q) a ]
    """
    chi_vec = array_module(chi).tile(chi.ravel(), 2)
    mean_chi_vec = chi_vec * mean
    ub_chi_vec = flatten_velocity(chi * ubx, chi * uby)

    M_chi = cfg.DXDY * Phi.T.dot(chi_vec[:, None] * Phi)
    c_chi = cfg.DXDY * Phi.T.dot(mean_chi_vec)
    g_chi = cfg.DXDY * Phi.T.dot(ub_chi_vec)

    return M_chi, c_chi, g_chi


def save_pod_galerkin_data(snapshots, basis_path, operators_path, source):
    """Build and save the ZIP's POD basis and Galerkin operators."""
    settings = {key: getattr(cfg, key) for key in
                ("NX", "NY", "DX", "DY", "DT", "ETA", "NU", "U_IN", "POD_RANK")}
    metadata = json.dumps(dict(settings, source=str(source), array_backend=array_module(snapshots).__name__,
                               ADVECTION_SCHEME=cfg.ADVECTION_SCHEME,
                               IBM_TIME_INTEGRATION=cfg.IBM_TIME_INTEGRATION,
                               MOTION_AMPLITUDE_X=cfg.MOTION_AMPLITUDE_X,
                               MOTION_AMPLITUDE_Y=cfg.MOTION_AMPLITUDE_Y,
                               ROTATION_AMPLITUDE=cfg.ROTATION_AMPLITUDE), indent=2)
    print(f"Building POD basis from snapshots: {snapshots.shape}", flush=True)
    mean, Phi, singular_values, coeffs = compute_pod_basis_from_snapshots(snapshots, cfg.POD_RANK)
    print("Computing Galerkin operators b, A, N...", flush=True)
    b, A, N = compute_b_A_N(mean, Phi)
    div_l2, div_max = compute_basis_divergence_stats(Phi)

    np.savez_compressed(basis_path, mean=to_host(mean), Phi=to_host(Phi),
                        singular_values=to_host(singular_values), coeffs=to_host(coeffs), metadata=metadata, **settings)
    np.savez_compressed(operators_path, b=to_host(b), A=to_host(A), N=to_host(N),
                        div_l2=to_host(div_l2), div_max=to_host(div_max), metadata=metadata, **settings)
    print(f"Saved POD basis and Galerkin operators: {basis_path}, {operators_path}")
