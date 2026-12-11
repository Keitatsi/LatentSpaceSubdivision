"""Compare saved FOM, POD–Galerkin and LSS trajectories at the same times."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hayashi import config as cfg
from hayashi.core import body
from hayashi.core.numerics import apply_boundary_conditions, compute_divergence
from hayashi.core.visualization import compute_global_limit, masked_vorticity
from hayashi.experiment import BODY_FIELDS, read_manifest


def load_trajectory(path, steps):
    with np.load(path) as source:
        data = dict(source)
    if not np.array_equal(data["steps"], steps) or not np.allclose(data["times"], steps * cfg.DT):
        raise ValueError(f"Comparison steps or physical times do not match: {path}")
    for key in ("u", "v", "rho", "chi", "vorticity"):
        if data[key].shape != (len(steps), cfg.NY, cfg.NX) or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid field {key!r} in {path}")
    return data


def measure(model, reference, index):
    u, v, vort, rho = (model[key][index] for key in ("u", "v", "vorticity", "rho"))
    u0, v0, vort0, rho0 = (reference[key][index] for key in ("u", "v", "vorticity", "rho"))
    motion = tuple(reference[key][index] for key in BODY_FIELDS)
    xc, yc = motion[:2]
    solid = reference["chi"][index] > 0.5
    fluid = ~solid
    wake = fluid & (body.X > xc + cfg.RADIUS)
    wall = solid & (np.hypot(body.X - xc, body.Y - yc) >= cfg.RADIUS - 2 * max(cfg.DX, cfg.DY))
    ub, vb = body.compute_body_velocity(*motion)
    divergence = compute_divergence(u, v)[1:-1, 1:-1]
    u_bc, v_bc, _ = apply_boundary_conditions(u.copy(), v.copy())
    outer = np.ones_like(solid)
    outer[1:-1, 1:-1] = False

    flow_error = (u - u0) ** 2 + (v - v0) ** 2
    reference_energy = u0 ** 2 + v0 ** 2
    metrics = {}
    for name, region in (("fluid", fluid), ("wake", wake)):
        energy = reference_energy[region].sum()
        metrics[f"velocity_relative_l2_{name}"] = np.sqrt(flow_error[region].sum() / energy) if energy else None
        metrics[f"vorticity_rmse_{name}"] = np.sqrt(np.mean((vort[region] - vort0[region]) ** 2))
        metrics[f"smoke_rmse_{name}"] = np.sqrt(np.mean((rho[region] - rho0[region]) ** 2))
        metrics[f"divergence_rms_{name}"] = np.sqrt(np.mean(divergence[region[1:-1, 1:-1]] ** 2))
    metrics["wall_velocity_rms"] = np.sqrt(np.mean(((u - ub) ** 2 + (v - vb) ** 2)[wall]))
    metrics["outer_boundary_velocity_rms"] = np.sqrt(np.mean(((u - u_bc) ** 2 + (v - v_bc) ** 2)[outer]))
    return metrics


def save_gif(output, series):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    reference = series["FOM"]
    masks = reference["chi"]
    fluid = masks < 0.5
    lim = compute_global_limit([data["vorticity"] for data in series.values()], masks)
    smoke_max = max(float(data["rho"][fluid].max()) for data in series.values())
    extent = [-cfg.DX / 2, (cfg.NX - 0.5) * cfg.DX, -cfg.DY / 2, (cfg.NY - 0.5) * cfg.DY]
    fig, axes = plt.subplots(2, len(series), figsize=(3.5 * len(series) + 0.6, 4),
                             sharex=True, sharey=True, constrained_layout=True)
    for axis, label in zip(axes[0], series):
        axis.set_title(label)
    row_options = [("vorticity", cfg.CMAP, -lim, lim), ("rho", cfg.SMOKE_CMAP, 0.0, smoke_max or 1.0)]
    images = []
    for row, (field, cmap, vmin, vmax) in enumerate(row_options):
        for axis, data in zip(axes[row], series.values()):
            axis.set_facecolor("black")
            image = axis.imshow(masked_vorticity(data[field][0], masks[0]), origin="lower",
                                extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            images.append((image, data[field]))
        fig.colorbar(image, ax=axes[row].tolist(), label="Vorticity" if row == 0 else "Smoke density")
    title = fig.suptitle("")

    def update(index):
        for image, data in images:
            image.set_data(masked_vorticity(data[index], masks[index]))
        title.set_text(f"t = {reference['times'][index]:.1f}")

    animation = FuncAnimation(fig, update, frames=len(masks), blit=False)
    try:
        animation.save(output, writer="pillow", fps=cfg.FPS, dpi=cfg.DPI)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("lss", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gif", action="store_true")
    args = parser.parse_args()
    manifest = read_manifest(args.dataset)
    steps = np.asarray(manifest["compare_steps"])
    reference = load_trajectory(args.dataset / "fom.npz", steps)
    series = {"FOM": reference, "POD–Galerkin": load_trajectory(args.dataset / "pod.npz", steps)}
    for path in args.lss:
        if path.stem in series:
            raise ValueError(f"Use distinct rollout filenames: {path}")
        series[path.stem] = load_trajectory(path, steps)

    rows, timing = [], {}
    for name, model in series.items():
        same_motion = all(np.allclose(model[field], reference[field], rtol=0, atol=1e-12) for field in BODY_FIELDS)
        if not same_motion or not np.array_equal(model["chi"], reference["chi"]):
            raise ValueError(f"Cylinder motion or mask does not match FOM: {name}")
        for index, step in enumerate(steps):
            rows.append(dict(model=name, step=step, time=step * cfg.DT, **measure(model, reference, index)))
        keys = ("online_seconds", "seconds_per_sim_time", "platform", "device", "cpu_threads", "blas_threads",
                "array_backend", "smoke_backend",
                "pod_galerkin_seconds", "ibm_table_seconds", "init_seconds", "mode", "stride", "ls_split", "curl")
        timing[name] = {key: model[key].item() for key in keys if key in model}
        if "checkpoint" in model:
            training_path = Path(model["checkpoint"].item()) / "training.json"
            if training_path.is_file():
                training = json.loads(training_path.read_text())
                timing[name].update(training_seconds=training["seconds"], training_device=training["device"])

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "timing.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.gif:
        save_gif(args.output / "comparison.gif", series)
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
