"""Full-order Navier--Stokes + Brinkman IBM solver and dataset creation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hayashi import config as cfg
from hayashi.core import body
from hayashi.core.backend import array_module
from hayashi.core.numerics import (
    apply_boundary_conditions,
    apply_brinkman_penalty_semi_implicit,
    compute_advection,
    compute_divergence,
    compute_ibm_force,
    compute_laplacian,
    compute_vorticity,
    project,
)
from hayashi.core.pod import flatten_velocity


def initialize_state(*, xp=np):
    """Create initial velocity, pressure, mask, and body state."""
    p = xp.zeros((cfg.NY, cfg.NX), dtype=xp.float64)

    xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(0.0)
    chi = body.compute_mask(xc, yc, theta, xp=xp)
    ubx, uby = body.compute_body_velocity(xc, yc, theta, vxc, vyc, omega, xp=xp)
    u = xp.where(chi > 0.5, ubx, cfg.U_IN)
    v = xp.where(chi > 0.5, uby, 0.0)

    if cfg.ADD_INITIAL_PERTURBATION:
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        perturb_region = (body.X > cfg.XC0 + cfg.RADIUS) & (body.X < cfg.XC0 + 4.0 * cfg.RADIUS)
        # Use the same seeded perturbation on both backends.
        perturbation = np.zeros((cfg.NY, cfg.NX), dtype=np.float64)
        perturbation[perturb_region] = cfg.PERTURBATION_AMPLITUDE * rng.standard_normal(perturb_region.sum())
        v += xp.asarray(perturbation)

    apply_boundary_conditions(u, v, p)
    return u, v, p, chi, xc, yc, theta, vxc, vyc, omega


def step(u: np.ndarray, v: np.ndarray, p: np.ndarray, t: float):
    """
    Advance one FOM time step.

    This function is intentionally the same numerical update as the working
    monolithic script; only file I/O and orchestration are separated.
    """
    xp = array_module(u)
    xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(t)
    chi = body.compute_mask(xc, yc, theta, xp=xp)
    ubx, uby = body.compute_body_velocity(xc, yc, theta, vxc, vyc, omega, xp=xp)

    apply_boundary_conditions(u, v, p)

    adv_u, adv_v = compute_advection(u, v)
    lap_u = compute_laplacian(u)
    lap_v = compute_laplacian(v)

    if cfg.IBM_TIME_INTEGRATION == "explicit":
        fib_u, fib_v = compute_ibm_force(u, v, chi, ubx, uby)
        u_star = u + cfg.DT * (-adv_u + cfg.NU * lap_u + fib_u)
        v_star = v + cfg.DT * (-adv_v + cfg.NU * lap_v + fib_v)

    elif cfg.IBM_TIME_INTEGRATION == "semi_implicit":
        u_without_ibm = u + cfg.DT * (-adv_u + cfg.NU * lap_u)
        v_without_ibm = v + cfg.DT * (-adv_v + cfg.NU * lap_v)
        apply_boundary_conditions(u_without_ibm, v_without_ibm, p)
        u_star, v_star = apply_brinkman_penalty_semi_implicit(
            u_without_ibm, v_without_ibm, chi, ubx, uby
        )
    else:
        raise ValueError("IBM_TIME_INTEGRATION must be 'explicit' or 'semi_implicit'.")

    apply_boundary_conditions(u_star, v_star, p)
    u_new, v_new, p_new = project(u_star, v_star, p)

    return u_new, v_new, p_new, chi, xc, yc, theta, vxc, vyc, omega


def _metadata() -> str:
    data: dict[str, Any] = {
        "NY": cfg.NY,
        "NX": cfg.NX,
        "DX": cfg.DX,
        "DY": cfg.DY,
        "DT": cfg.DT,
        "ETA": cfg.ETA,
        "NU": cfg.NU,
        "U_IN": cfg.U_IN,
        "RE": cfg.RE,
        "RADIUS": cfg.RADIUS,
        "XC0": cfg.XC0,
        "YC0": cfg.YC0,
        "MOVE_CYLINDER": cfg.MOVE_CYLINDER,
        "MOTION_AMPLITUDE": cfg.MOTION_AMPLITUDE,
        "MOTION_AMPLITUDE_X": getattr(cfg, "MOTION_AMPLITUDE_X", 0.0),
        "MOTION_AMPLITUDE_Y": getattr(cfg, "MOTION_AMPLITUDE_Y", cfg.MOTION_AMPLITUDE),
        "MOTION_PERIOD": cfg.MOTION_PERIOD,
        "MOTION_PHASE_X": getattr(cfg, "MOTION_PHASE_X", 0.0),
        "MOTION_PHASE_Y": getattr(cfg, "MOTION_PHASE_Y", 0.0),
        "ROTATION_AMPLITUDE": getattr(cfg, "ROTATION_AMPLITUDE", 0.0),
        "ROTATION_PERIOD": getattr(cfg, "ROTATION_PERIOD", cfg.MOTION_PERIOD),
        "ROTATION_PHASE": getattr(cfg, "ROTATION_PHASE", 0.0),
        "IBM_TIME_INTEGRATION": cfg.IBM_TIME_INTEGRATION,
        "ADVECTION_SCHEME": cfg.ADVECTION_SCHEME,
        "N_POISSON": cfg.N_POISSON,
        "SNAPSHOT_START_STEP": cfg.SNAPSHOT_START_STEP,
        "SNAPSHOT_END_STEP": cfg.SNAPSHOT_END_STEP,
        "MAX_SNAPSHOTS": cfg.MAX_SNAPSHOTS,
        "POD_RANK": cfg.POD_RANK,
        "ROM_START_STEP": cfg.ROM_START_STEP,
        "ROM_N_FRAMES": cfg.ROM_N_FRAMES,
        "ROM_STEPS_PER_FRAME": cfg.ROM_STEPS_PER_FRAME,
        "ENABLE_TIMING": getattr(cfg, "ENABLE_TIMING", True),
        "TIMING_WARMUP_STEPS": getattr(cfg, "TIMING_WARMUP_STEPS", 0),
    }
    return json.dumps(data, indent=2)


def run_fom_dataset() -> dict[str, np.ndarray | str]:
    """
    Run the FOM once and collect all data needed downstream.

    Saved data includes:
      * POD snapshots from SNAPSHOT_START_STEP to SNAPSHOT_END_STEP
      * the initial FOM state for ROM projection at ROM_START_STEP
      * FOM comparison frames at the same times that the ROM script will save
      * optional FOM-only GIF frames using the original animation interval
    """
    print("2D incompressible Navier--Stokes + Brinkman IBM")
    print("FOM dataset generation")
    print(f"Grid: NY={cfg.NY}, NX={cfg.NX}, cylinder R={cfg.RADIUS}")
    print(f"U_IN={cfg.U_IN}, NU={cfg.NU}, D={cfg.DIAMETER}, Re={cfg.RE:.1f}")
    print(f"DT={cfg.DT}, ETA={cfg.ETA}, DT/ETA={cfg.DT / cfg.ETA:.2f}")
    print(f"Advection scheme: {cfg.ADVECTION_SCHEME}")
    print(f"IBM time integration: {cfg.IBM_TIME_INTEGRATION}")

    print(f"Cylinder motion: {body.motion_description()}")

    u, v, p, chi, xc, yc, theta, vxc, vyc, omega = initialize_state()
    t = 0.0
    step_count = 0

    snapshot_steps = set(
        np.linspace(
            cfg.SNAPSHOT_START_STEP,
            cfg.SNAPSHOT_END_STEP,
            cfg.MAX_SNAPSHOTS,
            dtype=int,
        ).tolist()
    )
    compare_steps = cfg.ROM_START_STEP + np.arange(1, cfg.ROM_N_FRAMES + 1) * cfg.ROM_STEPS_PER_FRAME
    compare_step_set = set(compare_steps.tolist())
    gif_steps = np.arange(1, cfg.N_FRAMES + 1) * cfg.STEPS_PER_FRAME
    gif_step_set = set(gif_steps.tolist()) if cfg.SAVE_FOM_GIF else set()

    total_steps = int(
        max(
            cfg.SNAPSHOT_END_STEP,
            cfg.N_FRAMES * cfg.STEPS_PER_FRAME,
            cfg.ROM_START_STEP + cfg.ROM_N_FRAMES * cfg.ROM_STEPS_PER_FRAME,
        )
    )

    snapshots: list[np.ndarray] = []
    snapshot_steps_saved: list[int] = []
    snapshot_times: list[float] = []

    compare_u: list[np.ndarray] = []
    compare_v: list[np.ndarray] = []
    compare_vorticity: list[np.ndarray] = []
    compare_chi: list[np.ndarray] = []
    compare_times: list[float] = []
    compare_xc: list[float] = []
    compare_yc: list[float] = []
    compare_theta: list[float] = []
    compare_vxc: list[float] = []
    compare_vyc: list[float] = []
    compare_omega: list[float] = []

    fom_gif_vorticity: list[np.ndarray] = []
    fom_gif_chi: list[np.ndarray] = []
    fom_gif_times: list[float] = []
    fom_gif_xc: list[float] = []
    fom_gif_yc: list[float] = []
    fom_gif_theta: list[float] = []

    initial_u_at_rom_start = None
    initial_v_at_rom_start = None
    initial_p_at_rom_start = None
    initial_time_at_rom_start = None

    timing_enabled = bool(getattr(cfg, "ENABLE_TIMING", True))
    timing_warmup_steps = max(0, int(getattr(cfg, "TIMING_WARMUP_STEPS", 0)))
    fom_step_time_sec = 0.0
    fom_timed_steps = 0

    for _ in range(total_steps):
        tic = time.perf_counter()
        u, v, p, chi_old, xc_old, yc_old, theta_old, vxc_old, vyc_old, omega_old = step(u, v, p, t)
        elapsed = time.perf_counter() - tic

        next_step_count = step_count + 1
        if timing_enabled and next_step_count > timing_warmup_steps:
            fom_step_time_sec += elapsed
            fom_timed_steps += 1

        t += cfg.DT
        step_count = next_step_count

        # For stored visualization/comparison, use the body state at the same
        # final time as the velocity field, matching the old ROM GIF script.
        xc, yc, theta, vxc, vyc, omega = body.compute_body_motion(t)
        chi = body.compute_mask(xc, yc, theta)

        if step_count == cfg.ROM_START_STEP:
            initial_u_at_rom_start = u.copy()
            initial_v_at_rom_start = v.copy()
            initial_p_at_rom_start = p.copy()
            initial_time_at_rom_start = float(t)

        if cfg.COLLECT_SNAPSHOTS and step_count in snapshot_steps:
            snapshots.append(flatten_velocity(u, v).copy())
            snapshot_steps_saved.append(step_count)
            snapshot_times.append(float(t))

        if step_count in compare_step_set:
            vort = compute_vorticity(u, v)
            compare_u.append(u.copy())
            compare_v.append(v.copy())
            compare_vorticity.append(vort.astype(np.float32))
            compare_chi.append(chi.astype(np.float32))
            compare_times.append(float(t))
            compare_xc.append(float(xc))
            compare_yc.append(float(yc))
            compare_theta.append(float(theta))
            compare_vxc.append(float(vxc))
            compare_vyc.append(float(vyc))
            compare_omega.append(float(omega))

        if step_count in gif_step_set:
            vort = compute_vorticity(u, v)
            fom_gif_vorticity.append(vort.astype(np.float32))
            fom_gif_chi.append(chi.astype(np.float32))
            fom_gif_times.append(float(t))
            fom_gif_xc.append(float(xc))
            fom_gif_yc.append(float(yc))
            fom_gif_theta.append(float(theta))

        if cfg.PRINT_EVERY_FOM_STEP and step_count % cfg.PRINT_EVERY_FOM_STEP == 0:
            div_l2 = np.sqrt(np.mean(compute_divergence(u, v) ** 2))
            fluid = chi < 0.5
            vort = compute_vorticity(u, v)
            vort_abs_99 = np.percentile(np.abs(vort[fluid]), 99.0)
            print(
                f"step={step_count:6d}/{total_steps}, t={t:8.2f}, "
                f"xc={xc:6.2f}, yc={yc:6.2f}, theta={theta:6.3f}, "
                f"vxc={vxc:7.4f}, vyc={vyc:7.4f}, omega={omega:7.4f}, div_l2={div_l2:.3e}, "
                f"vort_abs_99={vort_abs_99:.3e}, snapshots={len(snapshots)}, "
                f"compare={len(compare_u)}"
            )

    if initial_u_at_rom_start is None:
        raise RuntimeError("ROM_START_STEP was not reached during FOM run.")
    if len(snapshots) < cfg.POD_RANK:
        print(f"Warning: only {len(snapshots)} snapshots were collected for POD_RANK={cfg.POD_RANK}.")

    if fom_timed_steps > 0:
        fom_timestep_avg_sec = fom_step_time_sec / fom_timed_steps
        fom_sec_per_sim_time = fom_timestep_avg_sec / cfg.DT
    else:
        fom_timestep_avg_sec = np.nan
        fom_sec_per_sim_time = np.nan

    if timing_enabled:
        print("FOM timing: pure time stepping only")
        print("  Excluded: snapshot copies, vorticity calculation, GIF data preparation, npz I/O")
        print(
            f"  timed_steps={fom_timed_steps}, warmup_skipped={min(timing_warmup_steps, total_steps)}, "
            f"avg_step={fom_timestep_avg_sec:.6e} sec/step, "
            f"sec_per_sim_time={fom_sec_per_sim_time:.6e} sec/unit-time"
        )

    dataset: dict[str, np.ndarray | str] = {
        "snapshots": np.column_stack(snapshots) if snapshots else np.empty((cfg.N_STATE, 0)),
        "snapshot_steps": np.asarray(snapshot_steps_saved, dtype=np.int64),
        "snapshot_times": np.asarray(snapshot_times, dtype=np.float64),
        "compare_u": np.asarray(compare_u),
        "compare_v": np.asarray(compare_v),
        "compare_vorticity": np.asarray(compare_vorticity),
        "compare_chi": np.asarray(compare_chi),
        "compare_steps": np.asarray(compare_steps, dtype=np.int64),
        "compare_times": np.asarray(compare_times, dtype=np.float64),
        "compare_xc": np.asarray(compare_xc, dtype=np.float64),
        "compare_yc": np.asarray(compare_yc, dtype=np.float64),
        "compare_theta": np.asarray(compare_theta, dtype=np.float64),
        "compare_vxc": np.asarray(compare_vxc, dtype=np.float64),
        "compare_vyc": np.asarray(compare_vyc, dtype=np.float64),
        "compare_omega": np.asarray(compare_omega, dtype=np.float64),
        "initial_u_at_rom_start": initial_u_at_rom_start,
        "initial_v_at_rom_start": initial_v_at_rom_start,
        "initial_p_at_rom_start": initial_p_at_rom_start,
        "rom_start_step": np.asarray(cfg.ROM_START_STEP, dtype=np.int64),
        "rom_start_time": np.asarray(initial_time_at_rom_start, dtype=np.float64),
        "fom_gif_vorticity": np.asarray(fom_gif_vorticity),
        "fom_gif_chi": np.asarray(fom_gif_chi),
        "fom_gif_times": np.asarray(fom_gif_times, dtype=np.float64),
        "fom_gif_xc": np.asarray(fom_gif_xc, dtype=np.float64),
        "fom_gif_yc": np.asarray(fom_gif_yc, dtype=np.float64),
        "fom_gif_theta": np.asarray(fom_gif_theta, dtype=np.float64),
        "NY": np.asarray(cfg.NY, dtype=np.int64),
        "NX": np.asarray(cfg.NX, dtype=np.int64),
        "DX": np.asarray(cfg.DX, dtype=np.float64),
        "DY": np.asarray(cfg.DY, dtype=np.float64),
        "DT": np.asarray(cfg.DT, dtype=np.float64),
        "ETA": np.asarray(cfg.ETA, dtype=np.float64),
        "NU": np.asarray(cfg.NU, dtype=np.float64),
        "U_IN": np.asarray(cfg.U_IN, dtype=np.float64),
        "fom_total_steps": np.asarray(total_steps, dtype=np.int64),
        "fom_timed_steps": np.asarray(fom_timed_steps, dtype=np.int64),
        "fom_timing_warmup_steps": np.asarray(timing_warmup_steps, dtype=np.int64),
        "fom_timestep_total_sec": np.asarray(fom_step_time_sec, dtype=np.float64),
        "fom_timestep_avg_sec": np.asarray(fom_timestep_avg_sec, dtype=np.float64),
        "fom_sec_per_sim_time": np.asarray(fom_sec_per_sim_time, dtype=np.float64),
        "metadata": _metadata(),
    }
    return dataset


def save_fom_dataset(path: Path = cfg.FOM_DATASET_PATH) -> dict[str, np.ndarray | str]:
    """Run the FOM and save data/fom_dataset.npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = run_fom_dataset()
    np.savez_compressed(path, **dataset)
    print(f"Saved FOM dataset: {path}")
    return dataset
