"""GIF rendering utilities that only read saved arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

from hayashi import config as cfg


def masked_vorticity(vort: np.ndarray, chi: np.ndarray):
    return np.ma.masked_where(chi > 0.5, vort)


def _extent():
    return [0, cfg.NX * cfg.DX, 0, cfg.NY * cfg.DY]


def compute_limit_from_arrays(arrays: list[np.ndarray], chi: np.ndarray) -> float:
    if cfg.CLIM_MODE == "fixed":
        return cfg.VORT_ABS_FIXED

    fluid = chi < 0.5
    vals = []
    for arr in arrays:
        if np.any(fluid):
            vals.append(np.abs(arr[fluid]).ravel())
    if len(vals) == 0:
        return cfg.VORT_ABS_FIXED

    abs_vals = np.concatenate(vals)
    if abs_vals.size == 0:
        return cfg.VORT_ABS_FIXED
    limit = np.percentile(abs_vals, cfg.VORT_AUTO_PERCENTILE)
    return float(np.clip(limit, cfg.VORT_AUTO_MIN, cfg.VORT_AUTO_MAX))


def compute_global_limit(vort_lists: list[np.ndarray], masks: np.ndarray) -> float:
    if cfg.CLIM_MODE != "global_auto":
        return cfg.VORT_ABS_FIXED
    vals = []
    for frame_idx, chi in enumerate(masks):
        fluid = chi < 0.5
        for vort_list in vort_lists:
            vals.append(np.abs(vort_list[frame_idx][fluid]).ravel())
    abs_vals = np.concatenate(vals)
    limit = np.percentile(abs_vals, cfg.VORT_AUTO_PERCENTILE)
    return float(np.clip(limit, cfg.VORT_AUTO_MIN, cfg.VORT_AUTO_MAX))


def _motion_arrays(n_frames: int, yc: np.ndarray, xc: np.ndarray | None, theta: np.ndarray | None):
    """Return x/y/theta arrays, keeping old callers backward compatible."""
    yc = np.asarray(yc, dtype=np.float64)
    if xc is None:
        xc = np.full(n_frames, cfg.XC0, dtype=np.float64)
    else:
        xc = np.asarray(xc, dtype=np.float64)
    if theta is None:
        theta = np.zeros(n_frames, dtype=np.float64)
    else:
        theta = np.asarray(theta, dtype=np.float64)
    return xc, yc, theta


def _motion_title(xc: np.ndarray, yc: np.ndarray, theta: np.ndarray, i: int) -> str:
    return f"xc={xc[i]:.1f}, yc={yc[i]:.1f}, theta={theta[i]:.2f}"


def save_fom_gif(
    fom_vorts: np.ndarray,
    masks: np.ndarray,
    times: np.ndarray,
    yc: np.ndarray,
    out_path: Path = cfg.FOM_GIF_PATH,
    xc: np.ndarray | None = None,
    theta: np.ndarray | None = None,
):
    """Save FOM-only vorticity GIF from already-saved FOM arrays."""
    if len(fom_vorts) == 0:
        print("No FOM GIF frames found; skipping FOM GIF.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    xc, yc, theta = _motion_arrays(len(fom_vorts), yc, xc, theta)
    extent = _extent()
    black_cmap = ListedColormap(["black"])
    first_limit = cfg.VORT_ABS_FIXED

    fig = plt.figure(figsize=(10, 4), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.0, 0.035],
        left=0.07,
        right=0.93,
        bottom=0.16,
        top=0.82,
        wspace=0.08,
    )
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    im = ax.imshow(
        masked_vorticity(fom_vorts[0], masks[0]),
        origin="lower",
        extent=extent,
        cmap=cfg.CMAP,
        vmin=-first_limit,
        vmax=first_limit,
        interpolation="nearest",
    )
    mask_im = ax.imshow(
        np.ma.masked_where(masks[0] < 0.5, masks[0]),
        origin="lower",
        extent=extent,
        cmap=black_cmap,
        alpha=cfg.MASK_ALPHA,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"vorticity $\omega_z = \partial v/\partial x - \partial u/\partial y$")

    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    fig.canvas.draw()

    def update(i: int):
        im.set_array(masked_vorticity(fom_vorts[i], masks[i]))
        mask_im.set_array(np.ma.masked_where(masks[i] < 0.5, masks[i]))
        title.set_text(
            f"Moving cylinder wake, Re={cfg.RE:.0f}, {_motion_title(xc, yc, theta, i)}, "
            f"t={times[i]:.1f}"
        )
        return im, mask_im, title

    anim = FuncAnimation(fig, update, frames=len(fom_vorts), interval=30, blit=False)
    anim.save(out_path, writer="pillow", fps=cfg.FPS, dpi=cfg.DPI)
    plt.close(fig)
    print(f"Saved FOM GIF: {out_path}")


def save_rom_only_gif(
    rom_vorts: np.ndarray,
    masks: np.ndarray,
    times: np.ndarray,
    yc: np.ndarray,
    out_path: Path,
    xc: np.ndarray | None = None,
    theta: np.ndarray | None = None,
):
    """Save ROM-only animation with a fixed Matplotlib layout."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xc, yc, theta = _motion_arrays(len(rom_vorts), yc, xc, theta)
    extent = _extent()
    black_cmap = ListedColormap(["black"])
    global_limit = compute_global_limit([rom_vorts], masks)

    first_chi = masks[0]
    first_limit = global_limit if cfg.CLIM_MODE == "global_auto" else compute_limit_from_arrays(
        [rom_vorts[0]], first_chi
    )

    fig = plt.figure(figsize=(10, 4), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.0, 0.035],
        left=0.07,
        right=0.93,
        bottom=0.16,
        top=0.82,
        wspace=0.08,
    )
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    im = ax.imshow(
        masked_vorticity(rom_vorts[0], first_chi),
        origin="lower",
        extent=extent,
        cmap=cfg.CMAP,
        vmin=-first_limit,
        vmax=first_limit,
        interpolation="nearest",
    )
    mask_im = ax.imshow(
        np.ma.masked_where(first_chi < 0.5, first_chi),
        origin="lower",
        extent=extent,
        cmap=black_cmap,
        alpha=cfg.MASK_ALPHA,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"vorticity $\omega_z = \partial v/\partial x - \partial u/\partial y$")

    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    fig.canvas.draw()

    def update(i: int):
        chi = masks[i]
        if cfg.CLIM_MODE == "global_auto":
            limit = global_limit
        else:
            limit = compute_limit_from_arrays([rom_vorts[i]], chi)
        im.set_array(masked_vorticity(rom_vorts[i], chi))
        im.set_clim(-limit, limit)
        mask_im.set_array(np.ma.masked_where(chi < 0.5, chi))
        title.set_text(
            f"POD--Galerkin ROM vorticity, t={times[i]:07.1f}, "
            f"{_motion_title(xc, yc, theta, i)}"
        )
        return im, mask_im, title

    anim = FuncAnimation(fig, update, frames=len(rom_vorts), interval=30, blit=False)
    anim.save(out_path, writer="pillow", fps=cfg.FPS, dpi=cfg.DPI)
    plt.close(fig)
    print(f"Saved ROM GIF: {out_path}")


def save_comparison_gif(
    fom_vorts: np.ndarray,
    rom_vorts: np.ndarray,
    masks: np.ndarray,
    times: np.ndarray,
    yc: np.ndarray,
    out_path: Path,
    xc: np.ndarray | None = None,
    theta: np.ndarray | None = None,
):
    """Save FOM/ROM comparison animation with a fixed Matplotlib layout."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xc, yc, theta = _motion_arrays(len(rom_vorts), yc, xc, theta)
    extent = _extent()
    black_cmap = ListedColormap(["black"])
    global_limit = compute_global_limit([fom_vorts, rom_vorts], masks)

    first_chi = masks[0]
    first_limit = global_limit if cfg.CLIM_MODE == "global_auto" else compute_limit_from_arrays(
        [fom_vorts[0], rom_vorts[0]], first_chi
    )

    fig = plt.figure(figsize=(14, 4.2), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[1.0, 1.0, 0.035],
        left=0.055,
        right=0.94,
        bottom=0.16,
        top=0.82,
        wspace=0.16,
    )
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])

    im_fom = axes[0].imshow(
        masked_vorticity(fom_vorts[0], first_chi),
        origin="lower",
        extent=extent,
        cmap=cfg.CMAP,
        vmin=-first_limit,
        vmax=first_limit,
        interpolation="nearest",
    )
    im_rom = axes[1].imshow(
        masked_vorticity(rom_vorts[0], first_chi),
        origin="lower",
        extent=extent,
        cmap=cfg.CMAP,
        vmin=-first_limit,
        vmax=first_limit,
        interpolation="nearest",
    )

    mask_fom = axes[0].imshow(
        np.ma.masked_where(first_chi < 0.5, first_chi),
        origin="lower",
        extent=extent,
        cmap=black_cmap,
        alpha=cfg.MASK_ALPHA,
        interpolation="nearest",
    )
    mask_rom = axes[1].imshow(
        np.ma.masked_where(first_chi < 0.5, first_chi),
        origin="lower",
        extent=extent,
        cmap=black_cmap,
        alpha=cfg.MASK_ALPHA,
        interpolation="nearest",
    )

    axes[0].set_title("FOM vorticity")
    axes[1].set_title("POD--Galerkin ROM vorticity")
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")

    cbar = fig.colorbar(im_rom, cax=cax)
    cbar.set_label(r"vorticity $\omega_z = \partial v/\partial x - \partial u/\partial y$")
    suptitle = fig.suptitle("", y=0.96)
    fig.canvas.draw()

    def update(i: int):
        chi = masks[i]
        if cfg.CLIM_MODE == "global_auto":
            limit = global_limit
        else:
            limit = compute_limit_from_arrays([fom_vorts[i], rom_vorts[i]], chi)

        im_fom.set_array(masked_vorticity(fom_vorts[i], chi))
        im_rom.set_array(masked_vorticity(rom_vorts[i], chi))
        im_fom.set_clim(-limit, limit)
        im_rom.set_clim(-limit, limit)
        mask_fom.set_array(np.ma.masked_where(chi < 0.5, chi))
        mask_rom.set_array(np.ma.masked_where(chi < 0.5, chi))
        suptitle.set_text(
            f"FOM vs POD--Galerkin ROM, t={times[i]:07.1f}, "
            f"{_motion_title(xc, yc, theta, i)}"
        )
        return im_fom, im_rom, mask_fom, mask_rom, suptitle

    anim = FuncAnimation(fig, update, frames=len(rom_vorts), interval=30, blit=False)
    anim.save(out_path, writer="pillow", fps=cfg.FPS, dpi=cfg.DPI)
    plt.close(fig)
    print(f"Saved comparison GIF: {out_path}")
