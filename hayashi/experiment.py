"""Prepare the cylinder dataset and run its held-out POD–Galerkin baseline."""

import argparse
import json
import os
import platform
from pathlib import Path
import tempfile

import numpy as np

from hayashi import config as cfg
from hayashi.core import body, fom_solver
from hayashi.core.backend import cuda_module, device_name, select_visible_gpu, synced_time, to_host
from hayashi.core.galerkin import save_pod_galerkin_data
from hayashi.core.numerics import compute_vorticity
from hayashi.core.pod import compute_pod_basis_from_snapshots, flatten_velocity
from hayashi.core.rom_solver import PODData, rom_step
from hayashi.core.smoke import smoke_step


BODY_FIELDS = ("xc", "yc", "theta", "vxc", "vyc", "omega")
PHYSICS_FIELDS = (
    "NX", "NY", "DX", "DY", "DT", "XC0", "YC0", "RADIUS", "MOVE_CYLINDER",
    "MOTION_AMPLITUDE_X", "MOTION_AMPLITUDE_Y", "MOTION_PERIOD", "MOTION_PHASE_X",
    "MOTION_PHASE_Y", "ROTATION_AMPLITUDE", "ROTATION_PERIOD", "ROTATION_PHASE",
    "U_IN", "NU", "ETA", "N_POISSON", "ADVECTION_SCHEME", "IBM_TIME_INTEGRATION",
    "ADD_INITIAL_PERTURBATION", "PERTURBATION_AMPLITUDE", "RANDOM_SEED",
    "SMOKE_KAPPA", "SMOKE_ADVECTION_SCHEME", "SMOKE_RHO_MAX", "SMOKE_CLIP_DENSITY",
    "SMOKE_MASK_SOLID", "SMOKE_SOURCE_MODE", "SMOKE_SOURCE_STRENGTH", "SMOKE_SOURCE_X",
    "SMOKE_SOURCE_Y", "SMOKE_SOURCE_SIGMA_X", "SMOKE_SOURCE_SIGMA_Y", "SMOKE_SOURCE_FOLLOWS_BODY_Y",
)


def read_manifest(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["physics"] != {name: getattr(cfg, name) for name in PHYSICS_FIELDS}:
        raise ValueError("Hayashi physics settings changed after dataset generation.")
    return manifest


def save_frames(path, frames, **metadata):
    arrays = {key: np.asarray([row[key] for row in frames]) for key in frames[0]}
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged_path = Path(temporary) / path.name
        np.savez_compressed(staged_path, **arrays, **metadata)
        staged_path.replace(path)


def frame(step, u, v, rho, motion, mask, diagnostics=True):
    fields = dict(steps=step, times=step * cfg.DT, u=to_host(u).copy(), v=to_host(v).copy(),
                  rho=to_host(rho).copy(), chi=to_host(mask > 0.5), **dict(zip(BODY_FIELDS, motion)))
    if diagnostics:
        fields["vorticity"] = to_host(compute_vorticity(u, v))
    if not all(np.isfinite(fields[name]).all() for name in ("u", "v", "rho")):
        raise FloatingPointError(f"Nonfinite rollout field at step {step}.")
    return fields


def timing_metadata(elapsed, manifest, device="CPU", *, xp=np, smoke_backend=None):
    duration = cfg.DT * (manifest["compare_steps"][-1] - manifest["start_step"])
    return dict(online_seconds=elapsed, seconds_per_sim_time=elapsed / duration,
                device=device, array_backend=xp.__name__, smoke_backend=smoke_backend or xp.__name__,
                platform=platform.platform(),
                cpu_threads=os.environ.get("OMP_NUM_THREADS", "default"),
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS", "default"))


def write_lss_metadata(output, manifest, num_scenes, num_frames, velocity_scale, density_scale):
    values = dict(resolution_x=cfg.NX, resolution_y=cfg.NY, resolution_z=1,
                  time_step=cfg.DT * manifest["stride"], num_param=4,
                  num_train_scenes=num_scenes - 1, smoke_scale=density_scale,
                  fom_time_step=cfg.DT, stride=manifest["stride"])
    for i, (name, lower, upper, count) in enumerate((
        ("scenes", 0, num_scenes - 1, num_scenes),
        ("frames", 0, num_frames - 1, num_frames),
        ("yc", *manifest["control_bounds"][0], 0),
        ("vyc", *manifest["control_bounds"][1], 0),
    )):
        values.update({f"p{i}": name, f"min_{name}": lower, f"max_{name}": upper, f"num_{name}": count})
    (output / "args.txt").write_text("".join(f"{key}: {value}\n" for key, value in values.items()))
    np.savetxt(output / "v_range.txt", [-velocity_scale, velocity_scale])
    np.savetxt(output / "d_range.txt", [0.0, density_scale])


def prepare_dataset(output, stride, history_frames, *, xp=np):
    start = cfg.ROM_START_STEP
    end = cfg.SNAPSHOT_END_STEP
    first = start - (history_frames - 1) * stride
    if stride < 1 or cfg.ROM_STEPS_PER_FRAME % stride or (end - start) % stride:
        raise ValueError("Stride must divide both the comparison frame interval and the training window.")
    if history_frames < 1 or first < 1 or end <= start or cfg.ROM_N_FRAMES < 1:
        raise ValueError("The training window must follow at least one FOM step of history.")
    if not cfg.MOVE_CYLINDER or not cfg.MOTION_AMPLITUDE_Y or cfg.MOTION_AMPLITUDE_X or cfg.ROTATION_AMPLITUDE:
        raise ValueError("This experiment expects a vertically translating cylinder.")
    if output.exists():
        raise FileExistsError(f"Dataset directory already exists: {output}")

    # Both reduced models see the same training trajectories. A fifth phase and
    # seed are reserved for validation, and the original ZIP settings for testing.
    phase = cfg.MOTION_PHASE_Y
    seed = cfg.RANDOM_SEED
    trajectories = [dict(split="train", scene=i, phase=phase + 2 * np.pi * fraction, seed=seed + i + 1)
                    for i, fraction in enumerate((0.125, 0.375, 0.625, 0.875))]
    trajectories += [dict(split="validation", scene=len(trajectories), phase=phase + np.pi / 2, seed=seed + 5),
                     dict(split="test", scene=None, phase=phase, seed=seed)]
    amplitude = abs(cfg.MOTION_AMPLITUDE_Y)
    max_speed = amplitude * 2 * np.pi / cfg.MOTION_PERIOD
    manifest = dict(physics={name: getattr(cfg, name) for name in PHYSICS_FIELDS},
                    generation_backend=xp.__name__,
                    stride=stride, start_step=start, history_frames=history_frames,
                    training_first_step=first, training_last_step=end,
                    compare_steps=list(range(start + cfg.ROM_STEPS_PER_FRAME,
                                             start + (cfg.ROM_N_FRAMES + 1) * cfg.ROM_STEPS_PER_FRAME,
                                             cfg.ROM_STEPS_PER_FRAME)),
                    control_bounds=[[cfg.YC0 - amplitude, cfg.YC0 + amplitude], [-max_speed, max_speed]],
                    trajectories=trajectories)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".hayashi-") as temporary:
        stage = Path(temporary) / "dataset"
        (stage / "v").mkdir(parents=True)
        (stage / "d").mkdir()
        try:
            generate_trajectories(stage, manifest, xp=xp)
        finally:
            cfg.MOTION_PHASE_Y, cfg.RANDOM_SEED = phase, seed
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(f"Saved dataset: {output}")


def generate_trajectories(output, manifest, *, xp=np):
    start = manifest["start_step"]
    first = manifest["training_first_step"]
    end = manifest["training_last_step"]
    stride = manifest["stride"]
    compare_steps = set(manifest["compare_steps"])
    sample_steps = set(range(first, end + 1, stride))
    history_steps = set(range(first, start + 1, stride))
    train_count = sum(scene["split"] == "train" for scene in manifest["trajectories"])
    n_per_train, extra = divmod(cfg.MAX_SNAPSHOTS, train_count)
    snapshots = []
    velocity_scale = density_scale = 0.0

    for case in manifest["trajectories"]:
        scene = case["scene"]
        train = case["split"] == "train"
        test = case["split"] == "test"
        cfg.MOTION_PHASE_Y, cfg.RANDOM_SEED = case["phase"], case["seed"]
        print(f"FOM: {case['split']} phase={case['phase']:.4f}, seed={case['seed']}", flush=True)
        pod_steps = set(np.linspace(cfg.SNAPSHOT_START_STEP, end, n_per_train + (scene < extra),
                                   dtype=int)) if train else set()
        saved_steps = history_steps | compare_steps if test else sample_steps
        limit = max(saved_steps)
        u, v, p, *_ = fom_solver.initialize_state(xp=xp)
        rho = xp.zeros_like(u)
        elapsed = 0.0
        tic = None
        history = []
        comparison = []

        for step in range(1, limit + 1):
            timed = test and step > start
            if timed and tic is None:
                tic = synced_time(xp)
            u, v, p, *_ = fom_solver.step(u, v, p, (step - 1) * cfg.DT)
            t = step * cfg.DT
            save = step in saved_steps
            if step > start or save:
                motion = body.compute_body_motion(t)
                mask = body.compute_mask(*motion[:3], xp=xp)
            if step > start:
                rho = smoke_step(rho, u, v, mask, t)
            if timed and save:
                elapsed += synced_time(xp) - tic
                tic = None

            if save and test:
                if step in history_steps:
                    history.append(frame(step, u, v, rho, motion, mask, diagnostics=False))
                else:
                    comparison.append(frame(step, u, v, rho, motion, mask))
            elif save:
                index = (step - first) // stride
                name = f"{scene}_{index}.npz"
                control = np.array([[motion[1]], [motion[4]]], dtype=np.float64)
                velocity = to_host(xp.stack((u, v), axis=-1).astype(xp.float32))
                density = to_host(rho.astype(xp.float32))
                if not np.isfinite(velocity).all() or not np.isfinite(density).all():
                    raise FloatingPointError(f"Nonfinite FOM field in {case['split']} at step {step}.")
                np.savez_compressed(output / "v" / name, x=velocity, y=control)
                np.savez_compressed(output / "d" / name, x=density, y=control)
                if train:
                    velocity_scale = max(velocity_scale, float(np.max(np.abs(velocity))))
                    density_scale = max(density_scale, float(density.max()))
            if step in pod_steps:
                snapshots.append(flatten_velocity(u, v))

        if test:
            save_frames(output / "history.npz", history)
            save_frames(output / "fom.npz", comparison,
                        **timing_metadata(elapsed, manifest, device_name(xp), xp=xp))

    if min(velocity_scale, density_scale) <= 0:
        raise ValueError("Nonzero velocity and smoke are required in the training trajectories.")
    for path in (output / "d").glob("*.npz"):
        with np.load(path) as data:
            density, control = data["x"], data["y"]
        np.savez_compressed(path, x=density / density_scale, y=control)
    np.save(output / "pod_snapshots.npy", to_host(xp.column_stack(snapshots)))
    write_lss_metadata(output, manifest, train_count + 1, len(sample_steps), velocity_scale, density_scale)


def run_pod(dataset, *, xp=np):
    manifest = read_manifest(dataset)
    path = dataset / "pod_snapshots.npy"
    tic = synced_time(xp)
    basis_path, operators_path = dataset / "pod_basis.npz", dataset / "galerkin_operators.npz"
    save_pod_galerkin_data(xp.asarray(np.load(path)), basis_path, operators_path, path)
    build_seconds = synced_time(xp) - tic
    pod = PODData(basis_path, operators_path, cfg.ROM_RANK, xp=xp)
    with np.load(dataset / "history.npz") as history:
        u, v, rho = (xp.asarray(history[name][-1]) for name in ("u", "v", "rho"))
    a = pod.project(u, v)

    compare_steps = set(manifest["compare_steps"])
    frames = []
    elapsed = 0.0
    # Initialize the CUDA kernels and linear algebra handles before timing.
    if xp is not np:
        t0 = manifest["start_step"] * cfg.DT
        warm_u, warm_v = pod.reconstruct(rom_step(a, pod, t0))
        warm_mask = body.compute_mask(*body.compute_body_motion(t0 + cfg.DT)[:3], xp=xp)
        smoke_step(rho.copy(), warm_u, warm_v, warm_mask, t0 + cfg.DT)
    tic = None
    for step in range(manifest["start_step"] + 1, max(compare_steps) + 1):
        if tic is None:
            tic = synced_time(xp)
        t = step * cfg.DT
        a = rom_step(a, pod, t - cfg.DT)
        u, v = pod.reconstruct(a)
        motion = body.compute_body_motion(t)
        mask = body.compute_mask(*motion[:3], xp=xp)
        rho = smoke_step(rho, u, v, mask, t)
        if step in compare_steps:
            elapsed += synced_time(xp) - tic
            tic = None
            frames.append(frame(step, u, v, rho, motion, mask))
    path = dataset / "pod.npz"
    save_frames(path, frames, rank=pod.r, pod_galerkin_seconds=build_seconds,
                ibm_table_seconds=pod.ibm_xy_lookup_build_sec + pod.ibm_y_lookup_build_sec,
                **timing_metadata(elapsed, manifest, device_name(xp), xp=xp))
    print(f"Saved POD–Galerkin rollout: {path}")


def check_gpu(xp):
    """Check FOM, smoke and POD linear algebra on CUDA against the CPU solver."""
    print(f"Checking GPU solver on {device_name(xp)}", flush=True)
    cpu_state = fom_solver.initialize_state()
    gpu_state = fom_solver.initialize_state(xp=xp)
    cpu_rho = np.zeros_like(cpu_state[0])
    gpu_rho = xp.zeros_like(gpu_state[0])
    snapshots = []
    for step in range(1, 6):
        end_time = step * cfg.DT
        motion = body.compute_body_motion(end_time)
        cpu_state = fom_solver.step(*cpu_state[:3], end_time - cfg.DT)
        gpu_state = fom_solver.step(*gpu_state[:3], end_time - cfg.DT)
        cpu_mask = body.compute_mask(*motion[:3])
        gpu_mask = body.compute_mask(*motion[:3], xp=xp)
        cpu_rho = smoke_step(cpu_rho, *cpu_state[:2], cpu_mask, end_time)
        gpu_rho = smoke_step(gpu_rho, *gpu_state[:2], gpu_mask, end_time)
        np.testing.assert_array_equal(to_host(gpu_mask), cpu_mask)
        for name, cpu, gpu in zip(("u", "v", "p", "rho"), (*cpu_state[:3], cpu_rho), (*gpu_state[:3], gpu_rho)):
            np.testing.assert_allclose(to_host(gpu), cpu, rtol=1e-9, atol=1e-11,
                                       err_msg=f"GPU/CPU mismatch in {name} at step {step}")
        snapshots.append(flatten_velocity(*gpu_state[:2]))
    samples = xp.column_stack(snapshots)
    _, basis, singular_values, _ = compute_pod_basis_from_snapshots(samples, 3)
    _, _, reference_values, _ = compute_pod_basis_from_snapshots(to_host(samples), 3)
    np.testing.assert_allclose(to_host(singular_values), reference_values, rtol=1e-9, atol=1e-11)
    gram = cfg.DXDY * basis.T.dot(basis)
    rhs = xp.arange(3, dtype=xp.float64)
    np.testing.assert_allclose(to_host(xp.linalg.solve(gram, rhs)), to_host(rhs), rtol=1e-9, atol=1e-11)
    print("GPU/CPU parity passed for five FOM and smoke steps, POD SVD, and reduced linear solve.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Generate training, validation and test trajectories")
    prepare.add_argument("dataset", type=Path)
    prepare.add_argument("--stride", type=int, default=10)
    prepare.add_argument("--history-frames", type=int, default=2)
    pod = commands.add_parser("pod", help="Build POD from training trajectories and roll out on the test case")
    pod.add_argument("dataset", type=Path)
    check = commands.add_parser("check-gpu", help="Check FOM, smoke and POD linear algebra on CUDA")
    for command in (prepare, pod, check):
        command.add_argument("--gpu-id", type=int, default=0 if command is check else -1,
                             help="CUDA ordinal within the available devices, or -1 for CPU")
    args = parser.parse_args()
    if args.command == "check-gpu" and args.gpu_id < 0:
        check.error("--gpu-id must select a GPU")
    if args.gpu_id >= 0:
        select_visible_gpu(args.gpu_id)
        xp = cuda_module()
    else:
        xp = np
    with np.errstate(over="raise", invalid="raise"):
        if args.command == "prepare":
            prepare_dataset(args.dataset, args.stride, args.history_frames, xp=xp)
        elif args.command == "pod":
            run_pod(args.dataset, xp=xp)
        else:
            check_gpu(xp)


if __name__ == "__main__":
    main()
