"""Plot generalization across neural PDE architectures.

The input data are transcribed from the user-provided 4-bit Burgers tables.
The SIREN and PirateNet LaTeX table labels were swapped in that source; this
script follows the model names stated in the table captions.

The provided data contain FP32 plus four quantized methods.  The figure treats
FP32 as a reference baseline rather than inventing a missing PTQ series.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullFormatter,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "paper" / "figures" / "architecture_generalization_data.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "paper" / "figures"

MODEL_ORDER = ["MLP", "SIREN", "PirateNet", "Fourier", "Poseidon-L"]
METHOD_ORDER = ["VNQ", "FP32", "TC-QAT", "PDE-QAT", "AWQ-PDE"]
QUANTIZED_METHODS = ["VNQ", "TC-QAT", "PDE-QAT", "AWQ-PDE"]

# Paul Tol's light palette (colorblind-friendly), with a neutral FP32 reference.
METHOD_STYLES = {
    "VNQ": {
        "label": "VNQ (Ours)",
        "color": "#77AADD",
        "edgecolor": "#355F83",
        "hatch": "////",
    },
    "FP32": {
        "label": "FP32 (reference)",
        "color": "#DDDDDD",
        "edgecolor": "#858585",
        "hatch": "",
    },
    "TC-QAT": {
        "label": "TC-QAT",
        "color": "#EE8866",
        "edgecolor": "#A7533E",
        "hatch": "",
    },
    "PDE-QAT": {
        "label": "PDE-QAT",
        "color": "#44BB99",
        "edgecolor": "#28765F",
        "hatch": "",
    },
    "AWQ-PDE": {
        "label": "AWQ-PDE",
        "color": "#FFAABB",
        "edgecolor": "#A85E70",
        "hatch": "",
    },
}

PANELS = [
    ("solution_mse", "Solution MSE"),
    ("pde_residual_mse", "PDE residual MSE"),
    ("periodic_boundary_error", "Periodic boundary error"),
    ("spectral_energy_error", "Spectral energy error"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--basename",
        default=None,
        help="Base filename for PDF, SVG, and PNG outputs (chosen from --mode by default).",
    )
    parser.add_argument(
        "--mode",
        choices=("relative", "raw"),
        default="relative",
        help=(
            "relative: divide every result by the matching architecture's FP32 error "
            "and use a linear axis; raw: show absolute errors on logarithmic axes."
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def load_data(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    required_columns = {"model", "method", *(key for key, _ in PANELS)}
    data: dict[str, dict[str, dict[str, float]]] = {}

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {path}")
        missing_columns = required_columns.difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(f"Missing columns in {path}: {sorted(missing_columns)}")

        for row in reader:
            model = row["model"]
            method = row["method"]
            if model in data and method in data[model]:
                raise ValueError(f"Duplicate row for {model}/{method}")
            metrics = {key: float(row[key]) for key, _ in PANELS}
            if any(not math.isfinite(value) or value <= 0 for value in metrics.values()):
                raise ValueError(f"All plotted values must be finite and positive: {row}")
            data.setdefault(model, {})[method] = metrics

    expected = {(model, method) for model in MODEL_ORDER for method in METHOD_ORDER}
    observed = {(model, method) for model, methods in data.items() for method in methods}
    if expected != observed:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"Incomplete data matrix; missing={missing}, extra={extra}")

    return data


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 8.0,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "legend.fontsize": 7.1,
            "legend.frameon": False,
            "hatch.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def add_best_method_star(ax: plt.Axes, x: float, y: float) -> None:
    """Add an NC Fig. 4-style vector star above a bar annotation."""
    drawing_area = DrawingArea(10, 10, 0, 0)
    star = Line2D(
        [5],
        [5],
        marker="*",
        markersize=9.5,
        linestyle="None",
        markerfacecolor="#FFD43B",
        markeredgecolor="#E53935",
        markeredgewidth=0.85,
    )
    drawing_area.add_artist(star)
    annotation = AnnotationBbox(
        drawing_area,
        (x, y),
        xycoords="data",
        xybox=(0, 10.5),
        boxcoords="offset points",
        box_alignment=(0.5, 0.0),
        frameon=False,
        pad=0,
        zorder=7,
    )
    ax.add_artist(annotation)


def plot(
    data: dict[str, dict[str, dict[str, float]]],
    mode: str = "relative",
) -> plt.Figure:
    if mode not in {"relative", "raw"}:
        raise ValueError(f"Unsupported plot mode: {mode}")

    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.35))
    axes_flat = axes.ravel()

    x = np.arange(len(MODEL_ORDER), dtype=float)
    group_width = 0.82
    bar_width = group_width / len(METHOD_ORDER)
    panel_letters = "abcd"

    for panel_index, (ax, (metric_key, metric_title)) in enumerate(zip(axes_flat, PANELS)):
        panel_values: list[float] = []
        fp32_values = np.array(
            [data[model]["FP32"][metric_key] for model in MODEL_ORDER],
            dtype=float,
        )
        vnq_bars = None
        vnq_values = None

        for method_index, method in enumerate(METHOD_ORDER):
            raw_values = np.array(
                [data[model][method][metric_key] for model in MODEL_ORDER],
                dtype=float,
            )
            values = raw_values / fp32_values if mode == "relative" else raw_values
            panel_values.extend(values.tolist())
            offset = (method_index - (len(METHOD_ORDER) - 1) / 2) * bar_width
            style = METHOD_STYLES[method]
            bars = ax.bar(
                x + offset,
                values,
                width=bar_width * 0.94,
                color=style["color"],
                edgecolor=style["edgecolor"],
                linewidth=0.50,
                hatch=style["hatch"],
                zorder=3,
            )
            if method == "VNQ":
                vnq_bars = bars
                vnq_values = values

        minimum = min(panel_values)
        maximum = max(panel_values)
        if mode == "relative":
            ax.set_yscale("linear")
            ax.set_ylim(0, maximum * 1.16)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
            ax.axhline(1.0, color="#777777", linewidth=0.70, linestyle=(0, (3, 2)), zorder=2)
            ax.set_ylabel("Relative error (FP32 = 1×)")

            if vnq_bars is not None and vnq_values is not None:
                for model, bar, value in zip(MODEL_ORDER, vnq_bars, vnq_values):
                    ax.annotate(
                        f"{value:.1f}×",
                        xy=(bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 2.5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=5.7,
                        color="#244A68",
                        fontweight="semibold",
                        clip_on=False,
                    )

                    # The star marks the best quantized method, not statistical
                    # significance. FP32 is a full-precision reference and is
                    # intentionally excluded from this comparison.
                    vnq_is_best = data[model]["VNQ"][metric_key] <= min(
                        data[model][method][metric_key]
                        for method in QUANTIZED_METHODS
                        if method != "VNQ"
                    )
                    if vnq_is_best:
                        add_best_method_star(
                            ax,
                            bar.get_x() + bar.get_width() / 2,
                            value,
                        )
        else:
            ax.set_yscale("log")
            ax.set_ylim(minimum / 1.85, maximum * 2.15)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylabel("Error (log scale)")

        ax.set_xlim(-0.58, len(MODEL_ORDER) - 0.42)
        ax.set_xticks(x, MODEL_ORDER)
        ax.set_title(f"{metric_title}  ↓", loc="left", pad=7.0)
        ax.text(
            -0.145,
            1.055,
            f"({panel_letters[panel_index]})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            clip_on=False,
        )

        ax.grid(axis="y", which="major", color="#D8D8D8", linewidth=0.55, alpha=0.85)
        if mode == "raw":
            ax.grid(axis="y", which="minor", visible=False)
        ax.tick_params(axis="x", pad=3.0)
        ax.tick_params(axis="y", pad=2.0)

    legend_handles = [
        Patch(
            facecolor=METHOD_STYLES[method]["color"],
            edgecolor=METHOD_STYLES[method]["edgecolor"],
            linewidth=0.55,
            hatch=METHOD_STYLES[method]["hatch"],
            label=METHOD_STYLES[method]["label"],
        )
        for method in METHOD_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=len(METHOD_ORDER),
        columnspacing=1.55,
        handlelength=1.8,
        handleheight=0.9,
    )

    if mode == "relative":
        fig.text(
            0.5,
            0.918,
            "Normalized independently within each architecture",
            ha="center",
            va="center",
            fontsize=7.0,
            color="#555555",
        )

    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.092, top=0.865, wspace=0.36, hspace=0.44)
    return fig


def save_outputs(fig: plt.Figure, output_dir: Path, basename: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / f"{basename}.{suffix}" for suffix in ("pdf", "svg", "png")]
    metadata = {
        "Title": "Generalization across neural PDE architectures",
        "Subject": "Four 4-bit Burgers error metrics across five neural PDE architectures",
        "Creator": "Matplotlib",
    }

    for output in outputs:
        kwargs: dict[str, object] = {
            "bbox_inches": "tight",
            "pad_inches": 0.05,
            "facecolor": "white",
        }
        if output.suffix == ".png":
            kwargs["dpi"] = dpi
        elif output.suffix == ".pdf":
            kwargs["metadata"] = metadata
        fig.savefig(output, **kwargs)

    return outputs


def main() -> None:
    args = parse_args()
    data = load_data(args.data.resolve())
    basename = args.basename or (
        "generalization_across_architectures_relative"
        if args.mode == "relative"
        else "generalization_across_architectures"
    )
    figure = plot(data, mode=args.mode)
    outputs = save_outputs(figure, args.output_dir.resolve(), basename, args.dpi)
    plt.close(figure)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
