"""Passive-scalar smoke solver driven by saved FOM/ROM velocity fields."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from hayashi import config as cfg
from hayashi.core import body
from hayashi.core.backend import array_module
from hayashi.core.numerics import compute_laplacian, gradient_central


def apply_smoke_boundary_conditions(rho: np.ndarray) -> np.ndarray:
    """
    Simple scalar boundary conditions.

    The velocity solver uses inflow at the left and outflow at the right.  For
    smoke, the density source is imposed by S(x,t), so all outer boundaries use
    zero-normal-gradient conditions.  This avoids injecting extra smoke from a
    boundary condition and keeps Step 5 independent of the FOM solver internals.
    """
    rho[:, 0] = rho[:, 1]
    rho[:, -1] = rho[:, -2]
    rho[0, :] = rho[1, :]
    rho[-1, :] = rho[-2, :]
    return rho


def compute_smoke_source(t: float, *, xp=np) -> np.ndarray:
    """Return S(x,t) for the scalar equation."""
    mode = getattr(cfg, "SMOKE_SOURCE_MODE", "gaussian")
    if mode == "none":
        return xp.zeros((cfg.NY, cfg.NX), dtype=xp.float64)
    if mode != "gaussian":
        raise ValueError("SMOKE_SOURCE_MODE must be 'gaussian' or 'none'.")

    sx = float(getattr(cfg, "SMOKE_SOURCE_SIGMA_X", 4.0))
    sy = float(getattr(cfg, "SMOKE_SOURCE_SIGMA_Y", sx))
    if sx <= 0.0 or sy <= 0.0:
        raise ValueError("SMOKE_SOURCE_SIGMA_X and SMOKE_SOURCE_SIGMA_Y must be positive.")

    x0 = float(getattr(cfg, "SMOKE_SOURCE_X", 12.0))
    if bool(getattr(cfg, "SMOKE_SOURCE_FOLLOWS_BODY_Y", False)):
        _, y0, _, _, _, _ = body.compute_body_motion(t)
    else:
        y0 = float(getattr(cfg, "SMOKE_SOURCE_Y", cfg.YC0))

    amp = float(getattr(cfg, "SMOKE_SOURCE_STRENGTH", 2.0e-2))
    grid_x, grid_y = body.grid(xp)
    exponent = -0.5 * (((grid_x - x0) / sx) ** 2 + ((grid_y - y0) / sy) ** 2)
    return amp * xp.exp(exponent)


def compute_scalar_advection_central(rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute u · grad(rho) with central differences."""
    drhodx, drhody = gradient_central(rho)
    return u * drhodx + v * drhody


def compute_scalar_advection_upwind(rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute u · grad(rho) with first-order upwind differences."""
    xp = array_module(rho)
    drhodx = xp.zeros_like(rho)
    drhody = xp.zeros_like(rho)

    ui = u[:, 1:-1]
    drhodx[:, 1:-1] = xp.where(
        ui >= 0.0,
        (rho[:, 1:-1] - rho[:, :-2]) / cfg.DX,
        (rho[:, 2:] - rho[:, 1:-1]) / cfg.DX,
    )

    vi = v[1:-1, :]
    drhody[1:-1, :] = xp.where(
        vi >= 0.0,
        (rho[1:-1, :] - rho[:-2, :]) / cfg.DY,
        (rho[2:, :] - rho[1:-1, :]) / cfg.DY,
    )

    return u * drhodx + v * drhody


def compute_scalar_advection(rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    scheme = getattr(cfg, "SMOKE_ADVECTION_SCHEME", "upwind")
    if scheme == "upwind":
        return compute_scalar_advection_upwind(rho, u, v)
    if scheme == "central":
        return compute_scalar_advection_central(rho, u, v)
    raise ValueError("SMOKE_ADVECTION_SCHEME must be 'upwind' or 'central'.")


def smoke_step(rho: np.ndarray, u: np.ndarray, v: np.ndarray, chi: np.ndarray, t: float) -> np.ndarray:
    """
    Advance one explicit Euler step of

        d rho/dt + u · grad rho = kappa Lap rho + S(x,t).
    """
    xp = array_module(rho)
    mask_solid = bool(getattr(cfg, "SMOKE_MASK_SOLID", True))
    apply_smoke_boundary_conditions(rho)
    if mask_solid:
        solid = chi > 0.5
        rho = xp.where(solid, 0.0, rho)

    advection = compute_scalar_advection(rho, u, v)
    diffusion = float(cfg.SMOKE_KAPPA) * compute_laplacian(rho)
    source = compute_smoke_source(t, xp=xp)

    rho_new = rho + cfg.DT * (-advection + diffusion + source)

    if mask_solid:
        rho_new = xp.where(solid, 0.0, rho_new)
    if bool(getattr(cfg, "SMOKE_CLIP_DENSITY", True)):
        rho_new = xp.maximum(rho_new, 0.0)
        rho_max = getattr(cfg, "SMOKE_RHO_MAX", None)
        if rho_max is not None:
            rho_new = xp.minimum(rho_new, float(rho_max))

    apply_smoke_boundary_conditions(rho_new)
    return rho_new


def _load_saved_velocity(source: str, rank: int):
    """Load saved velocity frames from either 03 ROM output or 01 FOM output."""
    if source == "rom":
        path = Path(str(cfg.ROM_TRAJECTORY_TEMPLATE).format(rank=rank))
        if not path.exists():
            raise FileNotFoundError(f"Cannot find {path}. Run scripts/03_run_rom_save_trajectory.py first.")
        z = np.load(path)
        return {
            "path": path,
            "u": np.asarray(z["rom_u"], dtype=np.float64),
            "v": np.asarray(z["rom_v"], dtype=np.float64),
            "chi": np.asarray(z["rom_chi"], dtype=np.float64),
            "times": np.asarray(z["times"], dtype=np.float64),
            "steps": np.asarray(z["steps"], dtype=np.int64),
            "yc": np.asarray(z["yc"], dtype=np.float64),
        }

    if source == "fom":
        path = cfg.FOM_DATASET_PATH
        if not path.exists():
            raise FileNotFoundError(f"Cannot find {path}. Run scripts/01_run_fom_save_dataset.py first.")
        z = np.load(path)
        return {
            "path": path,
            "u": np.asarray(z["compare_u"], dtype=np.float64),
            "v": np.asarray(z["compare_v"], dtype=np.float64),
            "chi": np.asarray(z["compare_chi"], dtype=np.float64),
            "times": np.asarray(z["compare_times"], dtype=np.float64),
            "steps": np.asarray(z["compare_steps"], dtype=np.int64),
            "yc": np.asarray(z["compare_yc"], dtype=np.float64),
        }

    raise ValueError("SMOKE_VELOCITY_SOURCE must be 'rom' or 'fom'.")


def _metadata(source: str, rank: int, velocity_path: Path) -> str:
    data: dict[str, Any] = {
        "equation": "rho_t + u dot grad rho = SMOKE_KAPPA Lap rho + S(x,t)",
        "velocity_source": source,
        "velocity_path": str(velocity_path),
        "rank": rank,
        "DT": cfg.DT,
        "SMOKE_KAPPA": cfg.SMOKE_KAPPA,
        "SMOKE_ADVECTION_SCHEME": cfg.SMOKE_ADVECTION_SCHEME,
        "SMOKE_SOURCE_MODE": cfg.SMOKE_SOURCE_MODE,
        "SMOKE_SOURCE_STRENGTH": cfg.SMOKE_SOURCE_STRENGTH,
        "SMOKE_SOURCE_X": cfg.SMOKE_SOURCE_X,
        "SMOKE_SOURCE_Y": cfg.SMOKE_SOURCE_Y,
        "SMOKE_SOURCE_SIGMA_X": cfg.SMOKE_SOURCE_SIGMA_X,
        "SMOKE_SOURCE_SIGMA_Y": cfg.SMOKE_SOURCE_SIGMA_Y,
        "SMOKE_SOURCE_FOLLOWS_BODY_Y": cfg.SMOKE_SOURCE_FOLLOWS_BODY_Y,
        "SMOKE_MASK_SOLID": cfg.SMOKE_MASK_SOLID,
        "SMOKE_CLIP_DENSITY": cfg.SMOKE_CLIP_DENSITY,
        "SMOKE_RHO_MAX": cfg.SMOKE_RHO_MAX,
    }
    return json.dumps(data, indent=2)


def solve_smoke_from_saved_velocity(
    source: str | None = None,
    rank: int = cfg.ROM_RANK,
) -> dict[str, np.ndarray | str]:
    """
    Solve the smoke equation using saved FOM or ROM velocity frames.

    Saved velocity fields exist only at comparison frames.  Between two saved
    frames, this routine holds the current saved velocity fixed and advances
    rho with the same DT used by the flow solver.  This keeps Step 5 independent
    of both the FOM and ROM time integrators.
    """
    source = source or getattr(cfg, "SMOKE_VELOCITY_SOURCE", "rom")
    data = _load_saved_velocity(source, rank)

    u_frames = data["u"]
    v_frames = data["v"]
    chi_frames = data["chi"]
    times = data["times"]
    steps = data["steps"]
    yc = data["yc"]

    if not (len(u_frames) == len(v_frames) == len(chi_frames) == len(times) == len(steps)):
        raise ValueError("Saved velocity arrays have inconsistent frame counts.")
    if len(steps) == 0:
        raise ValueError("No saved velocity frames found for smoke solve.")

    start_step = int(getattr(cfg, "ROM_START_STEP", steps[0]))
    prev_step = start_step
    t = start_step * cfg.DT
    rho = np.zeros((cfg.NY, cfg.NX), dtype=np.float64)

    rho_frames: list[np.ndarray] = []
    source_frames: list[np.ndarray] = []

    print("Passive-scalar smoke solve")
    print(f"  velocity_source={source}, file={data['path']}")
    print(f"  kappa={cfg.SMOKE_KAPPA}, scheme={cfg.SMOKE_ADVECTION_SCHEME}, DT={cfg.DT}")
    print(f"  frames={len(steps)}, start_step={start_step}, first_saved_step={int(steps[0])}, last_saved_step={int(steps[-1])}")

    for frame, target_step in enumerate(steps):
        target_step = int(target_step)
        n_steps = target_step - prev_step
        if n_steps < 0:
            raise ValueError("Saved smoke target steps must be after ROM_START_STEP and increasing.")

        u = u_frames[frame]
        v = v_frames[frame]
        chi = chi_frames[frame]
        for _ in range(n_steps):
            rho = smoke_step(rho, u, v, chi, t)
            t += cfg.DT
            prev_step += 1

        # For saved output, use the source at the actual saved time.
        source_frames.append(compute_smoke_source(float(times[frame])).astype(np.float32))
        rho_frames.append(rho.astype(np.float32))

        if cfg.PRINT_EVERY_FRAME and frame % cfg.PRINT_EVERY_FRAME == 0:
            fluid = chi < 0.5
            rho_max = float(np.max(rho[fluid])) if np.any(fluid) else float(np.max(rho))
            rho_mean = float(np.mean(rho[fluid])) if np.any(fluid) else float(np.mean(rho))
            print(
                f"  frame={frame:4d}/{len(steps)}, step={target_step:6d}, "
                f"t={times[frame]:8.2f}, yc={yc[frame]:6.2f}, "
                f"rho_max={rho_max:.3e}, rho_mean={rho_mean:.3e}"
            )

    return {
        "rho": np.asarray(rho_frames, dtype=np.float32),
        "source": np.asarray(source_frames, dtype=np.float32),
        "chi": chi_frames.astype(np.float32),
        "times": times.astype(np.float64),
        "steps": steps.astype(np.int64),
        "yc": yc.astype(np.float64),
        "velocity_source": np.asarray(source),
        "rank": np.asarray(rank, dtype=np.int64),
        "metadata": _metadata(source, rank, data["path"]),
    }


def _masked_smoke(rho: np.ndarray, chi: np.ndarray):
    return np.ma.masked_where(chi > 0.5, rho)


def _smoke_extent():
    return [0, cfg.NX * cfg.DX, 0, cfg.NY * cfg.DY]


def _smoke_barrier_rgba(chi_frame: np.ndarray) -> np.ndarray:
    """Return an RGBA image that draws the solid body as black."""
    height, width = chi_frame.shape
    barrier = chi_frame > 0.5
    img = np.zeros((height, width, 4), dtype=np.uint8)
    img[barrier, 3] = 255
    return img


def _smoke_color_limits(rho: np.ndarray) -> tuple[float, float]:
    """Compute fixed color limits for all smoke frames."""
    mode = getattr(cfg, "SMOKE_CLIM_MODE", "percentile")

    if mode == "percentile":
        pmin = float(getattr(cfg, "SMOKE_VMIN_PERCENTILE", 5.0))
        pmax = float(getattr(cfg, "SMOKE_VMAX_PERCENTILE", 99.0))
        vmin = float(np.percentile(rho, pmin))
        vmax = float(np.percentile(rho, pmax))
    elif mode == "auto":
        vmin = 0.0
        vmax = float(np.max(rho))
    elif mode == "fixed":
        vmin = float(getattr(cfg, "SMOKE_VMIN_FIXED", 0.0))
        vmax = float(getattr(cfg, "SMOKE_VMAX_FIXED", 1.0))
    else:
        raise ValueError("SMOKE_CLIM_MODE must be 'percentile', 'auto', or 'fixed'.")

    if not np.isfinite(vmin):
        vmin = 0.0
    if (not np.isfinite(vmax)) or vmax <= vmin:
        vmax = vmin + 1.0e-12
    return vmin, vmax


def save_smoke_gif(smoke: dict[str, np.ndarray | str], out_path: Path) -> None:
    """Save a smoke-density GIF using the same style as the user's example."""
    rho_snapshots = np.asarray(smoke["rho"])
    chi_snapshots = np.asarray(smoke["chi"])
    times = np.asarray(smoke["times"])

    if len(rho_snapshots) == 0:
        print("No smoke frames found; skipping smoke GIF.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Fixed color scale over all frames, matching the requested style.
    vmin_rho, vmax_rho = _smoke_color_limits(rho_snapshots)

    fig_smoke, ax_smoke = plt.subplots(figsize=(10, 4))
    im_smoke = ax_smoke.imshow(
        rho_snapshots[0],
        origin="lower",
        cmap=getattr(cfg, "SMOKE_CMAP", "inferno"),
        vmin=vmin_rho,
        vmax=vmax_rho,
        interpolation="nearest",
    )

    # Overlay the solid-body mask as a black RGBA image.
    mask_im = ax_smoke.imshow(
        _smoke_barrier_rgba(chi_snapshots[0]),
        origin="lower",
        interpolation="none",
    )

    ax_smoke.set_xlabel("x")
    ax_smoke.set_ylabel("y")
    ax_smoke.set_aspect("equal")

    dt_title = float(getattr(cfg, "SMOKE_TITLE_DT", cfg.DT))

    def update_smoke(frame: int):
        im_smoke.set_array(rho_snapshots[frame])
        mask_im.set_array(_smoke_barrier_rgba(chi_snapshots[frame]))
        if bool(getattr(cfg, "SMOKE_TITLE_USE_SAVED_TIME", True)):
            title_t = float(times[frame])
        else:
            title_t = frame * dt_title
        ax_smoke.set_title(f"Smoke (ROM-driven)  t = {title_t:.2f}")
        return [im_smoke, mask_im, ax_smoke.title]

    ani_smoke = FuncAnimation(
        fig_smoke,
        update_smoke,
        frames=len(rho_snapshots),
        interval=int(getattr(cfg, "SMOKE_ANIMATION_INTERVAL", 30)),
        blit=True,
    )

    ani_smoke.save(
        out_path,
        writer="pillow",
        fps=int(getattr(cfg, "SMOKE_FPS", 20)),
        dpi=cfg.DPI,
    )
    plt.close(fig_smoke)
    print(f"Saved smoke GIF: {out_path}")


def save_smoke_trajectory(source: str | None = None, rank: int = cfg.ROM_RANK):
    """Solve smoke and save data/smoke_{velocity_source}_r{rank}.npz."""
    source = source or getattr(cfg, "SMOKE_VELOCITY_SOURCE", "rom")
    out_path = Path(str(cfg.SMOKE_DATA_TEMPLATE).format(velocity_source=source, rank=rank))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    smoke = solve_smoke_from_saved_velocity(source=source, rank=rank)
    np.savez_compressed(out_path, **smoke)
    print(f"Saved smoke trajectory: {out_path}")
    return smoke
