"""04. Render saved FOM and saved ROM trajectories.

No FOM or ROM time integration is performed here; this script only reads NPZ
files and draws GIFs.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from hayashi import config as cfg
from hayashi.core.visualization import save_comparison_gif, save_rom_only_gif


def main():
    rank = cfg.ROM_RANK
    rom_path = Path(str(cfg.ROM_TRAJECTORY_TEMPLATE).format(rank=rank))
    rom_gif_path = Path(str(cfg.ROM_GIF_TEMPLATE).format(rank=rank))
    compare_gif_path = Path(str(cfg.COMPARE_GIF_TEMPLATE).format(rank=rank))

    if not cfg.FOM_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {cfg.FOM_DATASET_PATH}. Run scripts/01_run_fom_save_dataset.py first."
        )
    if not rom_path.exists():
        raise FileNotFoundError(
            f"Cannot find {rom_path}. Run scripts/03_run_rom_save_trajectory.py first."
        )

    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fom = np.load(cfg.FOM_DATASET_PATH)
    rom = np.load(rom_path)

    fom_vorts = np.asarray(fom["compare_vorticity"])
    masks = np.asarray(fom["compare_chi"])
    times = np.asarray(fom["compare_times"])
    yc = np.asarray(fom["compare_yc"])
    xc = np.asarray(fom["compare_xc"]) if "compare_xc" in fom.files else None
    theta = np.asarray(fom["compare_theta"]) if "compare_theta" in fom.files else None
    rom_vorts = np.asarray(rom["rom_vorticity"])

    if cfg.SAVE_ROM_GIF:
        save_rom_only_gif(rom_vorts, masks, times, yc, rom_gif_path, xc=xc, theta=theta)

    save_comparison_gif(fom_vorts, rom_vorts, masks, times, yc, compare_gif_path, xc=xc, theta=theta)


if __name__ == "__main__":
    main()

