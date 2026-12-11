"""02. Build POD basis and Galerkin operators from saved FOM data."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from hayashi import config as cfg
from hayashi.core.galerkin import save_pod_galerkin_data


def main():
    if not cfg.FOM_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {cfg.FOM_DATASET_PATH}. Run scripts/01_run_fom_save_dataset.py first."
        )
    with np.load(cfg.FOM_DATASET_PATH) as fom:
        snapshots = np.asarray(fom["snapshots"], dtype=np.float64)
    save_pod_galerkin_data(snapshots, cfg.POD_BASIS_PATH, cfg.GALERKIN_OPERATORS_PATH, cfg.FOM_DATASET_PATH)


if __name__ == "__main__":
    main()
