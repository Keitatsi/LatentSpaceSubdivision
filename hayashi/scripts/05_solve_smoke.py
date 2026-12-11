"""05. Solve passive-scalar smoke using saved FOM/ROM velocity fields.

This script solves

    d rho / dt + u · grad rho = kappa Lap rho + S(x,t)

using the velocity frames already saved by script 01 or 03.  By default it uses
saved ROM velocity frames, so run 03 before this script.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from hayashi import config as cfg
from hayashi.core.smoke import save_smoke_gif, save_smoke_trajectory


def main():
    np.seterr(over="raise", invalid="raise")
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    source = cfg.SMOKE_VELOCITY_SOURCE
    rank = cfg.ROM_RANK
    smoke = save_smoke_trajectory(source=source, rank=rank)

    if cfg.SMOKE_SAVE_GIF:
        out_path = Path(str(cfg.SMOKE_GIF_TEMPLATE).format(velocity_source=source, rank=rank))
        save_smoke_gif(smoke, out_path)


if __name__ == "__main__":
    main()
