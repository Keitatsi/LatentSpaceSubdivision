"""01. Run FOM once and save the dataset used by all later scripts."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from hayashi import config as cfg
from hayashi.core.fom_solver import save_fom_dataset
from hayashi.core.visualization import save_fom_gif


def main():
    np.seterr(over="raise", invalid="raise")
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = save_fom_dataset(cfg.FOM_DATASET_PATH)

    if cfg.SAVE_FOM_GIF:
        save_fom_gif(
            dataset["fom_gif_vorticity"],
            dataset["fom_gif_chi"],
            dataset["fom_gif_times"],
            dataset["fom_gif_yc"],
            cfg.FOM_GIF_PATH,
            xc=dataset.get("fom_gif_xc"),
            theta=dataset.get("fom_gif_theta"),
        )


if __name__ == "__main__":
    main()
