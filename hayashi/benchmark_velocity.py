"""Measure velocity computation on the existing held-out Hayashi experiment."""

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from hayashi import config as cfg, lss
from hayashi.core import fom_solver
from hayashi.core.backend import cuda_module, device_name, select_visible_gpu, synced_time, to_host
from hayashi.core.rom_solver import PODData, rom_step
from hayashi.experiment import read_manifest


def benchmark_fom(manifest, xp):
    case = next(case for case in manifest["trajectories"] if case["split"] == "test")
    start, stop = manifest["start_step"], manifest["compare_steps"][-1]
    phase, seed = cfg.MOTION_PHASE_Y, cfg.RANDOM_SEED
    cfg.MOTION_PHASE_Y, cfg.RANDOM_SEED = case["phase"], case["seed"]
    try:
        # Existing histories contain velocity and density. Reproduce the initial
        # pressure as well, since Jacobi starts from the previous pressure field.
        state = fom_solver.initialize_state(xp=xp)
        for step in range(start):
            state = fom_solver.step(*state[:3], step * cfg.DT)
        tic = synced_time(xp)
        for step in range(start, stop):
            state = fom_solver.step(*state[:3], step * cfg.DT)
        elapsed = synced_time(xp) - tic
        if not all(np.isfinite(to_host(field)).all() for field in state[:3]):
            raise FloatingPointError("Nonfinite velocity or pressure in the FOM benchmark.")
        return elapsed
    finally:
        cfg.MOTION_PHASE_Y, cfg.RANDOM_SEED = phase, seed


def benchmark_pod(dataset, manifest, xp):
    pod = PODData(dataset / "pod_basis.npz", dataset / "galerkin_operators.npz", cfg.ROM_RANK, xp=xp)
    with np.load(dataset / "history.npz") as history:
        initial = pod.project(xp.asarray(history["u"][-1]), xp.asarray(history["v"][-1]))
    start, stop = manifest["start_step"], manifest["compare_steps"][-1]
    pod.reconstruct(rom_step(initial, pod, start * cfg.DT))

    results = {"rank": pod.r}
    for reconstruct, key in ((True, "velocity_seconds"), (False, "coefficients_seconds")):
        a = initial.copy()
        tic = synced_time(xp)
        for step in range(start, stop):
            a = rom_step(a, pod, step * cfg.DT)
            if reconstruct:
                u, v = pod.reconstruct(a)
        results[key] = synced_time(xp) - tic
        fields = (a, u, v) if reconstruct else (a,)
        if not all(np.isfinite(to_host(field)).all() for field in fields):
            raise FloatingPointError("Nonfinite field in the POD benchmark.")
    return results


def benchmark(dataset, checkpoint, gpu_id, *, steps=None):
    if checkpoint is None:
        manifest = read_manifest(dataset)
        xp = np
        if gpu_id >= 0:
            select_visible_gpu(gpu_id)
            xp = cuda_module()
    else:
        # The network and array backends share the one selected GPU.
        manifest, options, scales, network, xp = lss.load_prediction(dataset, checkpoint, gpu_id, gpu_id >= 0)

    start_step = manifest["start_step"]
    available_steps = manifest["compare_steps"][-1] - start_step
    if steps is not None:
        if not 1 <= steps <= available_steps:
            raise ValueError(f"--steps must be in [1, {available_steps}].")
        if checkpoint is not None and steps % manifest["stride"]:
            raise ValueError("--steps must be a multiple of the LSS stride when using a checkpoint.")
        stop_step = start_step + steps
        compare_steps = [step for step in manifest["compare_steps"] if step < stop_step] + [stop_step]
        manifest = dict(manifest, compare_steps=compare_steps)

    device = device_name(xp)
    start = start_step * cfg.DT
    end = manifest["compare_steps"][-1] * cfg.DT

    print(f"FOM on {device}: replaying initial state, then timing t={start:g} to {end:g}", flush=True)
    fom_seconds = benchmark_fom(manifest, xp)
    print("POD–Galerkin: timing existing basis and operators", flush=True)
    pod_results = benchmark_pod(dataset, manifest, xp)
    methods = {
        "FOM": {"velocity_seconds": fom_seconds, "scope": "velocity and pressure stepping"},
        "POD–Galerkin": dict(pod_results, scope="coefficient stepping and velocity reconstruction at every step"),
    }

    if checkpoint is not None:
        modes = ("vel", "velden") if options["ls_split"] else ("velden",)
        for mode in modes:
            print(f"LSS {mode}: timing existing checkpoint", flush=True)
            _, elapsed, _, feedback = lss.rollout(dataset, manifest, options, scales, network, xp, mode, timing_only=True)
            scope = ("velocity prediction with smoke feedback timed separately" if mode == "vel" else
                     "joint velocity and density prediction")
            methods[f"lss_{mode}"] = dict(velocity_seconds=elapsed - feedback, scope=scope,
                                          rollout_seconds=elapsed, smoke_feedback_seconds=feedback)

    for name, result in methods.items():
        seconds = result["velocity_seconds"]
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid velocity time for {name}: {seconds}")
        result["velocity_speedup_vs_fom"] = fom_seconds / seconds
    coefficients = pod_results["coefficients_seconds"]
    if not math.isfinite(coefficients) or coefficients <= 0:
        raise ValueError(f"Invalid POD coefficient time: {coefficients}")
    methods["POD–Galerkin"]["coefficients_speedup_vs_fom"] = fom_seconds / coefficients
    return dict(device=device, array_backend=xp.__name__, start_time=start, end_time=end,
                fom_steps=manifest["compare_steps"][-1] - start_step, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?", help="LSS checkpoint directory, if measuring LSS")
    parser.add_argument("--gpu-id", type=int, default=-1, help="CUDA ordinal within the available devices, or -1 for CPU")
    parser.add_argument("--steps", type=int, help="Time only this many FOM steps from the start of the comparison")
    parser.add_argument("--output", type=Path, help="Defaults to DATASET/comparison/velocity_timing.json")
    args = parser.parse_args()
    with np.errstate(over="raise", invalid="raise"):
        report = benchmark(args.dataset, args.checkpoint, args.gpu_id, steps=args.steps)

    output = args.output or args.dataset / "comparison" / "velocity_timing.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)

    print(f"{'Method':<25} {'Velocity (s)':>12} {'Speedup vs FOM':>16}")
    for name, result in report["methods"].items():
        print(f"{name:<25} {result['velocity_seconds']:>12.3f} {result['velocity_speedup_vs_fom']:>15.2f}x")
    pod = report["methods"]["POD–Galerkin"]
    print(f"{'POD coefficients only':<25} {pod['coefficients_seconds']:>12.3f} {pod['coefficients_speedup_vs_fom']:>15.2f}x")
    print(f"Saved velocity timings to {output}")


if __name__ == "__main__":
    main()
