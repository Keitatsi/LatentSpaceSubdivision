"""03. Run ROM only and save its trajectory.

This script intentionally does not import or call core.fom_solver.step().
The initial condition and comparison times are loaded from data/fom_dataset.npz.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from hayashi import config as cfg
from hayashi.core.rom_solver import save_rom_trajectory


def main():
    np.seterr(over="raise", invalid="raise")
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_rom_trajectory(rank=cfg.ROM_RANK)


if __name__ == "__main__":
    main()
