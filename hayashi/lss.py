"""Train the original LSS network and predict the held-out cylinder trajectory."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from hayashi import config as cfg
from hayashi.core import body
from hayashi.core.backend import array_module, cuda_module, select_visible_gpu, synced_time, to_host
from hayashi.core.backend import device_name as array_device_name
from hayashi.core.smoke import smoke_step
from hayashi.experiment import frame, read_manifest, save_frames, timing_metadata


def build_network(dataset, checkpoint, options, gpu_id, training):
    select_visible_gpu(gpu_id)
    os.environ["KERAS_BACKEND"] = "tensorflow"
    import tensorflow as tf
    from config import parser
    from keras_models_combined import RecursivePrediction

    if gpu_id >= 0:
        from keras import backend as keras_backend

        session_config = tf.ConfigProto(allow_soft_placement=True)
        # Leave room on this device for the CuPy physics arrays and kernels.
        session_config.gpu_options.allow_growth = True
        session = tf.Session(config=session_config)
        if not any(device.device_type == "GPU" for device in session.list_devices()):
            session.close()
            raise RuntimeError("The requested CUDA device is unavailable to TensorFlow.")
        keras_backend.set_session(session)
    config = parser.parse_args([])
    config.__dict__.update(options)
    config.res_x, config.res_y, config.res_z = cfg.NX, cfg.NY, 1
    config.data_type = ["velocity", "density"]
    config.dataset, config.data_path = dataset.name, str(dataset)
    config.model_dir, config.gpu_id = str(checkpoint), str(gpu_id)
    config.is_train = training
    network = RecursivePrediction(config=config, input_shape=(config.input_frame_count, cfg.NY, cfg.NX, 3),
                                  supervised_parameters=2, ls_supervision=True, decode_predictions=True,
                                  pred_gradient_loss=True, ls_split=config.ls_split)
    network._build_model()
    return network


def read_scales(dataset):
    return {"velocity": float(np.max(np.abs(np.loadtxt(dataset / "v_range.txt")))),
            "density": float(np.max(np.abs(np.loadtxt(dataset / "d_range.txt"))))}


def train(args):
    manifest = read_manifest(args.dataset)
    if not 1 <= args.window <= manifest["history_frames"] or args.frames <= args.window:
        raise ValueError("Use 1 <= window <= saved history frames and frames > window.")
    if args.epochs < 1 or args.batch_size < 1 or args.latent < 3 or not 0 <= args.split < 1:
        raise ValueError("Invalid epochs, batch size, latent dimension or latent split.")
    if args.split and not 0 < int(args.latent * args.split) < args.latent - 2:
        raise ValueError("Velocity and density each need a latent channel in addition to two control channels.")

    options = dict(repeat=4, filters=args.filters, z_num=args.latent, w_num=args.window,
                   input_frame_count=args.frames, ls_split=args.split, use_curl=args.curl,
                   batch_size=args.batch_size)
    scales = read_scales(args.dataset)
    network = build_network(args.dataset, args.checkpoint, options, args.gpu_id, training=True)
    from keras.callbacks import ModelCheckpoint
    from keras_data import BatchManager

    batches = BatchManager(network.config, args.frames, args.window)
    if batches.train_scene_count is None or batches.supervised_param_count != 2:
        raise ValueError("Training requires an explicit scene split and (yc, vyc) controls.")
    steps = [batches.steps_per_epoch(args.batch_size, validation=validation) for validation in (False, True)]
    if min(steps) < 1:
        raise ValueError("Reduce the batch size to fit the available training and validation windows.")
    generators = [batches.generator_ae_sequence(args.batch_size, validation=validation,
                                                 decode_predictions=True, ls_split_loss=args.split > 0)
                  for validation in (False, True)]
    args.checkpoint.mkdir(parents=True, exist_ok=False)
    metadata = dict(network=options, scales=scales, dataset=manifest)
    (args.checkpoint / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    weights = args.checkpoint / "best.weights.h5"
    callback = ModelCheckpoint(str(weights), monitor="val_loss", save_best_only=True,
                               save_weights_only=True, verbose=1)
    network._compile_model()
    tic = perf_counter()
    history = network.model.fit_generator(generators[0], steps_per_epoch=steps[0], epochs=args.epochs,
                                          validation_data=generators[1], validation_steps=steps[1],
                                          callbacks=[callback], max_queue_size=2, workers=1)
    metrics = dict(seconds=perf_counter() - tic, device=device_name(args.gpu_id),
                   history={key: [float(value) for value in values] for key, values in history.history.items()})
    (args.checkpoint / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if not weights.is_file():
        raise RuntimeError("No checkpoint was saved. Inspect the validation losses in training.json.")


def device_name(gpu_id):
    if gpu_id < 0:
        return "CPU"
    import tensorflow as tf
    from tensorflow.python.client import device_lib
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    return next(device.physical_device_desc for device in device_lib.list_local_devices(session_config=config)
                if device.device_type == "GPU")


def normalize_fields(u, v, rho, scales):
    # Keep the physical velocity component signs and use preprocess()'s row order.
    u, v, rho = (field[::-1].astype(np.float32) for field in (u, v, rho))
    return array_module(u).stack((u / scales["velocity"], v / scales["velocity"],
                     (rho / scales["density"]) * 2 - 1), axis=-1)


def decode_fields(fields, scales):
    u, v, *density = fields[::-1].astype(np.float64).transpose(2, 0, 1)
    rho = (density[0] + 1) * (0.5 * scales["density"]) if density else None
    return u * scales["velocity"], v * scales["velocity"], rho


def load_prediction(dataset, checkpoint, gpu_id, gpu_physics):
    if gpu_physics and gpu_id < 0:
        raise ValueError("--gpu-physics requires --gpu-id to select a GPU.")
    manifest = read_manifest(dataset)
    metadata = json.loads((checkpoint / "model.json").read_text())
    scales, options = metadata["scales"], metadata["network"]
    if manifest != metadata["dataset"] or scales != read_scales(dataset):
        raise ValueError("The checkpoint was trained on a different dataset or normalization.")
    network = build_network(dataset, checkpoint, options, gpu_id, training=False)
    xp = cuda_module() if gpu_physics else np
    network.model.load_weights(str(checkpoint / "best.weights.h5"))
    return manifest, options, scales, network, xp


def rollout(dataset, manifest, options, scales, network, xp, mode, *, timing_only=False):
    if mode == "vel" and not options["ls_split"]:
        raise ValueError("Vel requires a checkpoint trained with nonzero ls_split.")

    def predict_batch(model, values):
        # The legacy Keras API takes and returns host arrays.
        return xp.asarray(model.predict_on_batch(to_host(values)))

    encoder, decoder, predictor = network.ae._encoder, network.ae._decoder, network.pred.model
    lower, upper = xp.asarray(manifest["control_bounds"]).T

    def controls(yc, vyc):
        return 2 * (xp.stack((xp.asarray(yc), xp.asarray(vyc)), axis=-1) - lower) / (upper - lower) - 1

    window, stride = options["w_num"], manifest["stride"]
    start, compare_steps = manifest["start_step"], set(manifest["compare_steps"])
    with np.load(dataset / "history.npz") as history:
        if not np.array_equal(history["steps"][-window:], np.arange(start - (window - 1) * stride, start + 1, stride)):
            raise ValueError("The FOM initial history does not match the network's prediction interval.")
        fields = [xp.asarray(history[key][-window:]) for key in ("u", "v", "rho", "yc", "vyc")]
    tic = synced_time(xp)
    latent = predict_batch(encoder, xp.stack([normalize_fields(u, v, rho, scales) for u, v, rho in zip(*fields[:3])]))
    latent[:, -2:] = controls(*fields[3:])
    init_seconds = synced_time(xp) - tic
    rho = fields[2][-1]

    # Build the Keras prediction functions before measuring the comparison window.
    predict_batch(predictor, latent[None])
    predict_batch(decoder, latent[-1:])
    if xp is not np and mode == "vel":
        t0 = start * cfg.DT
        warm_mask = body.compute_mask(*body.compute_body_motion(t0 + cfg.DT)[:3], xp=xp)
        smoke_step(rho.copy(), fields[0][-1], fields[1][-1], warm_mask, t0 + cfg.DT)
    frames, elapsed = [], 0.0
    feedback_seconds = 0.0
    tic = None
    for step in range(start + stride, max(compare_steps) + 1, stride):
        if tic is None:
            tic = synced_time(xp)
        motion = body.compute_body_motion(step * cfg.DT)
        if not timing_only:
            mask = body.compute_mask(*motion[:3], xp=xp)
        next_latent = latent[-1] + predict_batch(predictor, latent[None])[0, -1]
        next_latent[-2:] = controls(motion[1], motion[4])
        decoded = predict_batch(decoder, next_latent[None])[0]
        if timing_only:
            decoded = decoded[..., :2]
        u, v, predicted_rho = decode_fields(decoded, scales)
        if not xp.isfinite(decoded).all():
            raise FloatingPointError(f"Nonfinite LSS prediction at FOM step {step}.")

        if mode == "vel":
            if timing_only:
                feedback_start = synced_time(xp)
                mask = body.compute_mask(*motion[:3], xp=xp)
            # Hold the predicted end-of-interval velocity for the physical substeps.
            for substep in range(step - stride + 1, step):
                t = substep * cfg.DT
                submask = body.compute_mask(*body.compute_body_motion(t)[:3], xp=xp)
                rho = smoke_step(rho, u, v, submask, t)
            rho = smoke_step(rho, u, v, mask, step * cfg.DT)
            encoded = predict_batch(encoder, normalize_fields(u, v, rho, scales)[None])[0]
            density_slice = slice(network.ls_split_idx, -2)
            next_latent[density_slice] = encoded[density_slice]
            if timing_only:
                feedback_seconds += synced_time(xp) - feedback_start
        else:
            rho = predicted_rho
        latent[:-1] = latent[1:].copy()
        latent[-1] = next_latent
        if step in compare_steps:
            elapsed += synced_time(xp) - tic
            tic = None
            if not timing_only:
                frames.append(frame(step, u, v, rho, motion, mask))

    return frames, elapsed, init_seconds, feedback_seconds


def predict(args):
    manifest, options, scales, network, xp = load_prediction(
        args.dataset, args.checkpoint, args.gpu_id, args.gpu_physics)
    frames, elapsed, init_seconds, _ = rollout(
        args.dataset, manifest, options, scales, network, xp, args.mode)

    output = args.output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    device = array_device_name(xp) if args.gpu_physics else device_name(args.gpu_id)
    smoke_backend = xp.__name__ if args.mode == "vel" else "network"
    save_frames(output, frames, mode=args.mode, stride=manifest["stride"], curl=options["use_curl"],
                ls_split=options["ls_split"], init_seconds=init_seconds,
                checkpoint=str(args.checkpoint.resolve()),
                **timing_metadata(elapsed, manifest, device, xp=xp, smoke_backend=smoke_backend))
    print(f"Saved LSS rollout: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    predict_parser = commands.add_parser("predict")
    for command in (train_parser, predict_parser):
        command.add_argument("dataset", type=Path)
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--gpu-id", type=int, default=-1,
                             help="CUDA ordinal within the available devices, or -1 for CPU")
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--frames", type=int, default=6, help="Total frames per training window")
    train_parser.add_argument("--window", type=int, default=2, help="LSTM input history length")
    train_parser.add_argument("--latent", type=int, default=16)
    train_parser.add_argument("--filters", type=int, default=24, choices=(12, 24, 32, 48, 64, 128))
    train_parser.add_argument("--split", type=float, default=0.66)
    train_parser.add_argument("--curl", action="store_true")
    train_parser.set_defaults(run=train)
    predict_parser.add_argument("output", type=Path)
    predict_parser.add_argument("--mode", choices=("vel", "velden"), default="vel")
    predict_parser.add_argument("--gpu-physics", action="store_true",
                                help="Run rollout arrays and Vel smoke integration on the selected GPU")
    predict_parser.set_defaults(run=predict)
    args = parser.parse_args()
    with np.errstate(over="raise", invalid="raise"):
        args.run(args)


if __name__ == "__main__":
    main()
