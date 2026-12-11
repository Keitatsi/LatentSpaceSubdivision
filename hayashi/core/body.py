"""Rigid-body motion, mask, and body velocity for the moving cylinder."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from hayashi import config as cfg

x = np.arange(cfg.NX) * cfg.DX
y = np.arange(cfg.NY) * cfg.DY
X, Y = np.meshgrid(x, y)


@lru_cache(maxsize=4)
def _cuda_grid(xp, device_id):
    return xp.asarray(X), xp.asarray(Y)


def grid(xp=np):
    return (X, Y) if xp is np else _cuda_grid(xp, xp.cuda.Device().id)


def _sinusoidal_motion(base: float, amplitude: float, period: float, phase: float, t: float):
    """Return q(t)=base+A sin(omega t+phase) and q_dot(t)."""
    if amplitude == 0.0:
        return float(base), 0.0
    if period <= 0.0:
        raise ValueError("Motion periods must be positive.")
    omega = 2.0 * np.pi / float(period)
    arg = omega * float(t) + float(phase)
    value = float(base) + float(amplitude) * np.sin(arg)
    velocity = float(amplitude) * omega * np.cos(arg)
    return value, velocity


def _motion_amplitudes() -> tuple[float, float, float]:
    """Return absolute amplitudes for the unified general rigid-body motion."""
    ax = float(getattr(cfg, "MOTION_AMPLITUDE_X", 0.0))
    ay = float(getattr(cfg, "MOTION_AMPLITUDE_Y", getattr(cfg, "MOTION_AMPLITUDE", 0.0)))
    atheta = float(getattr(cfg, "ROTATION_AMPLITUDE", 0.0))
    if not bool(getattr(cfg, "MOVE_CYLINDER", True)):
        return 0.0, 0.0, 0.0
    return ax, ay, atheta


def compute_body_motion(t: float):
    """
    Return q(t) and q_dot(t) for the circular cylinder.

    Returns
    -------
    xc, yc, theta, vxc, vyc, omega
        ``(xc, yc, theta)`` is the rigid-body state and
        ``(vxc, vyc, omega)`` is its time derivative.

    Notes
    -----
    The implementation no longer switches among vertical/horizontal/diagonal
    modes.  It always uses the general 2D rigid-body representation

        q(t) = (Xc(t), Yc(t), theta(t)).

    Pure vertical, pure horizontal, diagonal, rotation-only, and fixed-cylinder
    cases are obtained by setting the corresponding amplitudes in ``config.py``
    to zero or nonzero.
    """
    ax, ay, theta_amp = _motion_amplitudes()
    period_xy = float(getattr(cfg, "MOTION_PERIOD", 1200.0))
    phase_x = float(getattr(cfg, "MOTION_PHASE_X", 0.0))
    phase_y = float(getattr(cfg, "MOTION_PHASE_Y", 0.0))

    xc, vxc = _sinusoidal_motion(cfg.XC0, ax, period_xy, phase_x, t)
    yc, vyc = _sinusoidal_motion(cfg.YC0, ay, period_xy, phase_y, t)

    theta_period = float(getattr(cfg, "ROTATION_PERIOD", period_xy))
    theta_phase = float(getattr(cfg, "ROTATION_PHASE", 0.0))
    theta, omega = _sinusoidal_motion(0.0, theta_amp, theta_period, theta_phase, t)

    return xc, yc, theta, vxc, vyc, omega


def compute_mask(xc: float, yc: float, theta: float = 0.0, *, xp=np) -> np.ndarray:
    """
    Compute chi(x;q): chi=1 inside the circular body, 0 outside.

    ``theta`` is accepted for a unified rigid-body interface.  For a circular
    cylinder the mask is independent of orientation, but keeping this argument
    makes it straightforward to replace the circle by an ellipse or another
    body shape later.
    """
    del theta  # orientation does not change a circular mask
    grid_x, grid_y = grid(xp)
    r2 = (grid_x - xc) ** 2 + (grid_y - yc) ** 2
    return (r2 <= cfg.RADIUS**2).astype(np.float64)


def compute_body_velocity(
    xc: float,
    yc: float,
    theta: float,
    vxc: float,
    vyc: float,
    omega: float,
    *,
    xp=np,
):
    """
    Compute rigid-body velocity u_b(x;q,q_dot).

    In 2D, the rotational contribution is

        omega x (x - x_c) = (-omega (y-y_c), omega (x-x_c)).

    Therefore the full body velocity is translation plus rotation:

        u_bx = vxc - omega (Y-yc),
        u_by = vyc + omega (X-xc).
    """
    del theta  # currently not needed for a circular rigid body
    grid_x, grid_y = grid(xp)
    ubx = vxc - omega * (grid_y - yc)
    uby = vyc + omega * (grid_x - xc)
    return ubx.astype(np.float64), uby.astype(np.float64)


def is_pure_vertical_translation() -> bool:
    """
    Return True if the current amplitude settings reduce to pure vertical motion.

    This is kept only for legacy diagnostics.  The recommended ROM path uses the
    unified circular-cylinder xy-lookup, which also covers this case.
    """
    ax, _, theta_amp = _motion_amplitudes()
    return abs(ax) == 0.0 and abs(theta_amp) == 0.0


def motion_description() -> str:
    """Human-readable description used in logs and metadata."""
    ax, ay, theta_amp = _motion_amplitudes()
    period_xy = float(getattr(cfg, "MOTION_PERIOD", 1200.0))
    theta_period = float(getattr(cfg, "ROTATION_PERIOD", period_xy))
    vx_max = abs(ax) * 2.0 * np.pi / period_xy if period_xy > 0.0 else 0.0
    vy_max = abs(ay) * 2.0 * np.pi / period_xy if period_xy > 0.0 else 0.0
    omega_max = abs(theta_amp) * 2.0 * np.pi / theta_period if theta_period > 0.0 else 0.0

    if not bool(getattr(cfg, "MOVE_CYLINDER", True)) or (ax == 0.0 and ay == 0.0 and theta_amp == 0.0):
        return "fixed cylinder"

    return (
        "general rigid motion: "
        f"Xc={cfg.XC0}+{ax}*sin(2*pi*t/{period_xy}+{getattr(cfg, 'MOTION_PHASE_X', 0.0)}), "
        f"Yc={cfg.YC0}+{ay}*sin(2*pi*t/{period_xy}+{getattr(cfg, 'MOTION_PHASE_Y', 0.0)}), "
        f"theta={theta_amp}*sin(2*pi*t/{theta_period}+{getattr(cfg, 'ROTATION_PHASE', 0.0)}), "
        f"max(|vx|,|vy|,|omega|)=({vx_max:.4f},{vy_max:.4f},{omega_max:.4f})"
    )
