"""Plot vorticity and smoke-density errors from Hayashi comparison results."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


METRICS = (("vorticity", "Vorticity"), ("smoke", "Smoke density"))
STYLES = {
    "POD–Galerkin": ("POD–Galerkin", "#22658d", "-"),
    "lss_vel": ("LSS Vel", "#ad5a12", "--"),
    "lss_velden": ("LSS VelDen", "#873d80", "-."),
}


def read_errors(source, region):
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            contents = archive.read("comparison/metrics.csv").decode("utf-8-sig")
    else:
        contents = source.read_text(encoding="utf-8-sig")

    reader = csv.DictReader(contents.splitlines())
    columns = ["model", "time"] + [f"{metric}_rmse_{region}" for metric, _ in METRICS]
    if not set(columns).issubset(reader.fieldnames or []):
        raise ValueError(f"Missing comparison columns in {source}")

    series = defaultdict(list)
    for row in reader:
        model = row["model"]
        if model == "FOM":
            continue
        time, *errors = (float(row[column]) for column in columns[1:])
        if not all(map(math.isfinite, [time, *errors])) or min(errors) < 0:
            raise ValueError(f"Invalid time or RMSE for {model} in row {reader.line_num}")
        series[model].append((time, *errors))
    if not series:
        raise ValueError(f"No model errors found in {source}")

    reference_times = None
    for model, records in series.items():
        records.sort()
        times = [row[0] for row in records]
        if len(times) != len(set(times)) or (reference_times is not None and times != reference_times):
            raise ValueError(f"Duplicate or unmatched evaluation times for {model}")
        reference_times = times
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="comparison.zip or metrics.csv")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the two PNG files")
    parser.add_argument("--region", choices=("wake", "fluid"), default="wake")
    args = parser.parse_args()
    series = read_errors(args.source, args.region)
    args.output.mkdir(parents=True, exist_ok=True)
    region = "the wake" if args.region == "wake" else "the full fluid region"

    for column, (metric, label) in enumerate(METRICS, start=1):
        fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
        for model, records in series.items():
            name, color, linestyle = STYLES.get(model, (model, None, "-"))
            ax.plot([row[0] for row in records], [row[column] for row in records],
                    label=name, color=color, linestyle=linestyle, linewidth=1.8)
        ax.set_title(f"{label} error relative to the FOM in {region}", loc="left")
        ax.set_xlabel("Simulation time t")
        ax.set_ylabel(f"{label} RMSE")
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=False, ncol=len(series))
        if metric == "vorticity" and all(row[column] > 0 for records in series.values() for row in records):
            ax.set_yscale("log", subs=(2, 5))
            decimal = FuncFormatter(lambda value, _: f"{value:g}")
            ax.yaxis.set_major_formatter(decimal)
            ax.yaxis.set_minor_formatter(decimal)
            ax.grid(axis="y", which="minor", alpha=0.15)
        else:
            ax.set_yscale("symlog", linthresh=1e-4)
            ax.set_ylim(bottom=0)
        path = args.output / f"{metric}_rmse_{args.region}.png"
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
