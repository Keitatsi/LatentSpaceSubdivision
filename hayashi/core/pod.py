"""POD basis construction and projection/reconstruction utilities."""

import numpy as np

from hayashi import config as cfg
from hayashi.core.backend import array_module
from hayashi.core.numerics import compute_divergence


def flatten_velocity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Flatten a vector field into [u_x(:), u_y(:)]."""
    return array_module(u).concatenate([u.ravel(), v.ravel()])


def unflatten_velocity(vec: np.ndarray):
    """Unflatten [u_x(:), u_y(:)] into two NY x NX arrays."""
    ux = vec[: cfg.N_GRID].reshape(cfg.NY, cfg.NX)
    uy = vec[cfg.N_GRID :].reshape(cfg.NY, cfg.NX)
    return ux, uy


def inner_vec(a: np.ndarray, b: np.ndarray) -> float:
    """Discrete L2 inner product of two flattened vector fields."""
    return cfg.DXDY * float(np.dot(a, b))


def inner_fields(ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray) -> float:
    """Discrete L2 inner product of two 2D vector fields."""
    return cfg.DXDY * float(np.sum(ax * bx + ay * by))


def compute_pod_basis_from_snapshots(snapshots: np.ndarray, rank: int):
    """
    Compute POD mean and modes from a snapshot matrix.

    snapshots: ndarray with shape (N_STATE, n_snapshots)
    rank:      number of retained modes
    """
    if snapshots.ndim != 2 or snapshots.shape[0] != cfg.N_STATE:
        raise ValueError("snapshots must have shape (2*NY*NX, n_snapshots)")

    n_snap = snapshots.shape[1]
    if rank > n_snap:
        raise ValueError("rank must be <= number of snapshots")

    xp = array_module(snapshots)
    mean = snapshots.mean(axis=1)
    centered = snapshots - mean[:, None]

    weighted_centered = np.sqrt(cfg.DXDY) * centered
    U, singular_values, _ = xp.linalg.svd(weighted_centered, full_matrices=False)

    Phi = U[:, :rank] / np.sqrt(cfg.DXDY)
    coeffs = Phi.T.dot(cfg.DXDY * centered)

    return mean, Phi, singular_values, coeffs


def project_to_pod(u: np.ndarray, v: np.ndarray, mean: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """Project a full velocity field onto POD coordinates a."""
    vec = flatten_velocity(u, v)
    return Phi.T.dot(cfg.DXDY * (vec - mean))


def reconstruct_from_pod(a: np.ndarray, mean: np.ndarray, Phi: np.ndarray):
    """Reconstruct velocity field u_bar + Phi a."""
    vec = mean + Phi.dot(a)
    return unflatten_velocity(vec)


def compute_basis_divergence_stats(Phi: np.ndarray):
    """Return L2 and max divergence of each POD mode."""
    xp = array_module(Phi)
    shape = (Phi.shape[1], cfg.NY, cfg.NX)
    modes_x = Phi[:cfg.N_GRID].T.reshape(shape)
    modes_y = Phi[cfg.N_GRID:].T.reshape(shape)
    div = compute_divergence(modes_x, modes_y)
    return xp.sqrt((div**2).mean(axis=(1, 2))), xp.abs(div).max(axis=(1, 2))
