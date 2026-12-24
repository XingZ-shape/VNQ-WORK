"""Plot the saved E1--E3 pilot arrays without importing a model or running inference.

Only files inside the supplied run directory are inputs. Missing/failed cases are
reported in the figure catalog; they are never replaced by illustrative data.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = ("fp32", "minmax", "output_ptq")
HYPOTHESES = ("H0", "H1", "H2")
LABELS = {"fp32": "FP32", "minmax": "MinMax W4A32", "output_ptq": "Output-PTQ W4A32"}
COLORS = {"fp32": "#222222", "minmax": "#E69F00", "output_ptq": "#0072B2"}
MODEL_STYLES = {"fp32": "-", "minmax": "--", "output_ptq": "-."}
MODEL_MARKERS = {"fp32": "o", "minmax": "s", "output_ptq": "^"}
H_COLORS = {"H0": "#222222", "H1": "#009E73", "H2": "#AA4499"}
H_STYLES = {"H0": "--", "H1": "-.", "H2": ":"}
H_MARKERS = {"H0": "s", "H1": "o", "H2": "^"}
PANEL_IDS = ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "C3")
PILOT_NOTE = (
    "Pilot — one teacher artifact per PDE. "
    "Legacy Burgers seed not verified; no replicate uncertainty."
)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.25,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
    "svg.hashsalt": "results_pilot_v1",
    "pdf.fonttype": 42,
}


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _saved_plot_arrays(fig: Any) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Export the data actually passed to artists, including derived curves.

    The axis/artist map makes the NPZ independently readable. Reference lines
    in blended axes coordinates are omitted; physical line data are retained.
    """
    arrays: dict[str, np.ndarray] = {}
    descriptions = []
    for axis_index, ax in enumerate(fig.axes):
        info: dict[str, Any] = {"axis": axis_index, "title": ax.get_title(), "xlabel": ax.get_xlabel(),
                                "ylabel": ax.get_ylabel(), "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
                                "artists": []}
        for index, line in enumerate(ax.lines):
            if line.get_transform() != ax.transData:
                continue
            key = f"axis{axis_index}_line{index}"
            arrays[f"{key}_x"] = np.asarray(line.get_xdata(orig=False))
            arrays[f"{key}_y"] = np.asarray(line.get_ydata(orig=False))
            info["artists"].append({"kind": "line", "key": key, "label": line.get_label()})
        for index, collection in enumerate(ax.collections):
            key = f"axis{axis_index}_collection{index}"
            if isinstance(collection, matplotlib.collections.QuadMesh):
                arrays[f"{key}_coordinates"] = np.asarray(collection.get_coordinates())
                arrays[f"{key}_values"] = np.ma.asarray(collection.get_array()).filled(np.nan)
                info["artists"].append({"kind": "mesh", "key": key, "label": collection.get_label()})
            elif isinstance(collection, matplotlib.collections.PathCollection):
                arrays[f"{key}_xy"] = np.ma.asarray(collection.get_offsets()).filled(np.nan)
                info["artists"].append({"kind": "scatter", "key": key, "label": collection.get_label()})
        descriptions.append(info)
    return arrays, descriptions


def _axis_scale(ax: Any, values: Any, axis: str = "y") -> dict[str, Any]:
    """Use log only when every finite displayed value is strictly positive."""
    array = np.asarray(values, dtype=float).reshape(-1)
    array = array[np.isfinite(array)]
    setter = ax.set_yscale if axis == "y" else ax.set_xscale
    if array.size and np.all(array > 0):
        setter("log")
        return {"scale": "log", "data_changed": False}
    nonzero = np.abs(array[array != 0])
    threshold = max(float(nonzero.min()) * 0.1, 1e-15) if nonzero.size else 1e-12
    setter("symlog", linthresh=threshold)
    nonnegative = bool(array.size and np.all(array >= 0))
    if nonnegative:
        # The linear-scale autoscale margin can become an enormous negative
        # interval after switching to symlog. MSE/energy have no negative data.
        limit_setter = ax.set_ylim if axis == "y" else ax.set_xlim
        largest = float(array.max())
        limit_setter(0, largest * 1.12 if largest > 0 else threshold)
    return {"scale": "symlog", "linthresh": threshold, "data_changed": False, "nonnegative_axis": nonnegative}


def _split_lines(ax: Any, *, labels: bool = False) -> None:
    ax.axvspan(0.0, 0.4, color="#777777", alpha=0.045, zorder=0)
    ax.axvspan(0.4, 0.6, color="#777777", alpha=0.10, zorder=0)
    for value in (0.4, 0.6):
        ax.axvline(value, color="#999999", lw=0.7, ls=":", zorder=0)
    if labels:
        for position, label in ((0.2, "Identification"), (0.5, "Selection"), (0.8, "Test")):
            ax.text(position, 1.015, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color="#555555")


def _line(ax: Any, x: np.ndarray, y: np.ndarray, name: str, *, hypothesis: bool = False,
          label: str | None = None) -> None:
    palette = H_COLORS if hypothesis else COLORS
    styles = H_STYLES if hypothesis else MODEL_STYLES
    markers = H_MARKERS if hypothesis else MODEL_MARKERS
    ax.plot(x, y, color=palette[name], ls=styles[name], marker=markers[name],
            markersize=2.4, markevery=max(1, len(x) // 8), markerfacecolor="white",
            markeredgewidth=0.7, label=label or (name if hypothesis else LABELS[name]))


def _time_horizon(fields: dict[str, np.ndarray]) -> float:
    return max(float(np.asarray(fields["t"])[-1]), np.finfo(float).eps)


def _target_on_replay_grid(fields: dict[str, np.ndarray], replay: dict[str, np.ndarray],
                           key: str = "u") -> np.ndarray:
    source_x = np.asarray(fields["x"], dtype=float)
    replay_x = np.asarray(replay["x"], dtype=float)
    if source_x.shape != replay_x.shape or not np.allclose(source_x, replay_x, rtol=0, atol=1e-10):
        raise ValueError("Replay spatial grid differs from the saved base target grid")
    source_t = np.asarray(fields["t"], dtype=float)
    replay_t = np.asarray(replay["t"], dtype=float)
    values = np.asarray(fields[key], dtype=float)
    if values.shape != (len(source_t), len(source_x)):
        raise ValueError(f"Saved {key} must have shape (Nt, Nx)")
    if replay_t.min() < source_t.min() - 1e-10 or replay_t.max() > source_t.max() + 1e-10:
        raise ValueError("Replay times extend beyond the saved target; extrapolation is disabled")
    indices = np.searchsorted(source_t, replay_t).clip(0, len(source_t) - 1)
    if np.allclose(source_t[indices], replay_t, rtol=0, atol=1e-10):
        return values[indices]
    return np.column_stack([np.interp(replay_t, source_t, values[:, i]) for i in range(len(source_x))])


def _cumulative_trapezoid(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))]


def _replay_physics(replay: dict[str, np.ndarray], forcing: np.ndarray, nu0: float) -> dict[str, np.ndarray]:
    """Original-PDE diagnostics from a saved uniform periodic replay field."""
    x = np.asarray(replay["x"], dtype=float)
    t = np.asarray(replay["t"], dtype=float)
    u = np.asarray(replay["u"], dtype=float)
    if len(x) < 3 or not np.allclose(np.diff(x), x[1] - x[0], rtol=1e-8, atol=1e-12):
        raise ValueError("Replay balance/spectrum diagnostics require a uniform periodic spatial grid")
    if u.shape != (len(t), len(x)) or forcing.shape != u.shape:
        raise ValueError("Replay field and original forcing have incompatible shapes")
    if not np.isfinite(nu0):
        raise ValueError("Original H0 viscosity is missing; balance diagnostics cannot use a fitted viscosity")
    length = float(len(x) * (x[1] - x[0]))
    modes = 2 * np.pi * np.fft.rfftfreq(len(x), d=x[1] - x[0])
    coefficients = np.fft.rfft(u, axis=1, norm="forward")
    ux = np.fft.irfft(1j * modes[None, :] * coefficients, n=len(x), axis=1, norm="forward")
    weights = np.ones(coefficients.shape[1])
    weights[1:] = 2
    if len(x) % 2 == 0:
        weights[-1] = 1
    mass = length * u.mean(axis=1)
    energy = 0.5 * length * np.square(u).mean(axis=1)
    source_mass = length * forcing.mean(axis=1)
    source_energy = length * (u * forcing).mean(axis=1)
    dissipation = float(nu0) * length * np.square(ux).mean(axis=1)
    return {
        "t": t,
        "mass": mass,
        "energy": energy,
        "mass_balance_defect": mass - mass[0] - _cumulative_trapezoid(source_mass, t),
        "energy_balance_defect": energy - energy[0] + _cumulative_trapezoid(dissipation - source_energy, t),
        "modal_energy": 0.5 * length * np.square(np.abs(coefficients)) * weights[None, :],
    }


@dataclass
class _PlotRun:
    root: Path
    figures: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    fields: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)
    trajectories: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)
    metrics: list[dict[str, str]] = field(default_factory=list)
    replay_metrics: list[dict[str, str]] = field(default_factory=list)
    equations: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    replay_cache: dict[tuple[str, str, str, str], dict[str, np.ndarray] | None] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)
    source_aliases: dict[str, list[str]] = field(default_factory=dict)

    def issue(self, panel: str, reason: str, sources: list[str] | None = None) -> None:
        record = {"panel": panel, "reason": reason, "source_paths": sources or []}
        if record not in self.issues:
            self.issues.append(record)

    def read_json(self, relative: str, *, required: bool = True) -> dict[str, Any]:
        path = self.root / relative
        if not path.is_file():
            if required:
                self.issue("inputs", "File is missing", [relative])
            return {}
        try:
            with path.open(encoding="utf-8-sig") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            return data
        except (OSError, ValueError) as error:
            self.issue("inputs", f"Cannot read JSON: {error}", [relative])
            return {}

    def read_csv(self, relative: str) -> list[dict[str, str]]:
        path = self.root / relative
        if not path.is_file():
            self.issue("inputs", "File is missing", [relative])
            return []
        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return list(csv.DictReader(handle))
        except (OSError, ValueError) as error:
            self.issue("inputs", f"Cannot read CSV: {error}", [relative])
            return []

    def read_npz(self, relative: str, required_keys: tuple[str, ...], panel: str) -> dict[str, np.ndarray] | None:
        path = self.root / relative
        if not path.is_file():
            self.issue(panel, "Saved array file is missing", [relative])
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                values = {key: archive[key] for key in archive.files}
            missing = [key for key in required_keys if key not in values]
            if missing:
                raise ValueError(f"Missing array keys: {', '.join(missing)}")
            for key in required_keys:
                if not np.all(np.isfinite(values[key])):
                    raise ValueError(f"Array {key} contains nonfinite values")
            if "x" in values and "u" in values:
                if values["u"].shape != (len(values["t"]), len(values["x"])):
                    raise ValueError("u must have shape (Nt, Nx)")
                if not (np.all(np.diff(values["x"]) > 0) and np.all(np.diff(values["t"]) > 0)):
                    raise ValueError("Coordinates must be strictly increasing")
            return values
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.issue(panel, f"Cannot use saved arrays: {error}", [relative])
            return None

    def prepare(self) -> None:
        self.config = self.read_json("config.json")
        self.equations = self.read_json("identified_equations.json")
        self.metrics = self.read_csv("metrics.csv")
        self.replay_metrics = self.read_csv("replay_metrics.csv")
        for logical, values in (("identified_equations.json", self.equations), ("metrics.csv", self.metrics),
                                ("replay_metrics.csv", self.replay_metrics)):
            self.source_aliases[logical] = [logical] if values else []
        for pde in ("burgers", "heat"):
            # Mid-run plot-only calls may precede the runner's root aggregation.
            # Recover only missing cases from that same run's persisted files.
            nested_equations = self.read_json(f"{pde}/identified_equations.json", required=False)
            for model in MODELS:
                if model not in self.equations.get(pde, {}):
                    values = nested_equations.get(model)
                    relative = f"{pde}/identified_equations.json"
                    if not values:
                        relative = f"{pde}/{model}/identified_equations.json"
                        values = self.read_json(relative, required=False)
                    if values:
                        self.equations.setdefault(pde, {})[model] = values
                        self.source_aliases["identified_equations.json"].append(relative)
                if not any(row.get("pde") == pde and row.get("model") == model for row in self.metrics):
                    relative = f"{pde}/{model}/metrics.json"
                    values = self.read_json(relative, required=False)
                    if values:
                        self.metrics.append({**values, "pde": pde, "model": model})
                        self.source_aliases["metrics.csv"].append(relative)
            relative = f"{pde}/replay_metrics.csv"
            if (self.root / relative).is_file():
                nested_rows = self.read_csv(relative)
                identity_keys = ("pde", "model", "hypothesis", "start_kind", "level")
                existing = {tuple(row.get(key, "") for key in identity_keys) for row in self.replay_metrics}
                additions = [row for row in nested_rows if tuple(row.get(key, "") for key in identity_keys) not in existing]
                if additions:
                    self.replay_metrics.extend(additions)
                    self.source_aliases["replay_metrics.csv"].append(relative)
            self.fields[pde] = {}
            self.trajectories[pde] = {}
            for model in MODELS:
                stem = f"{pde}/{model}"
                values = self.read_npz(f"{stem}/fields.npz", ("x", "t", "u", "exact"), "inputs")
                if values is not None:
                    self.fields[pde][model] = values
                values = self.read_npz(f"{stem}/trajectories.npz", ("t",), "inputs")
                if values is not None:
                    self.trajectories[pde][model] = values

    def replay(self, pde: str, model: str, hypothesis: str, start_kind: str = "matched") -> dict[str, np.ndarray] | None:
        key = (pde, model, hypothesis, start_kind)
        if key in self.replay_cache:
            return self.replay_cache[key]
        stem = f"{pde}/{model}/replays/base_{start_kind}_{hypothesis}"
        status = self.read_json(f"{stem}.json", required=False)
        if not status:
            rows = [row for row in self.replay_metrics if row.get("pde") == pde and row.get("model") == model
                    and row.get("hypothesis") == hypothesis and row.get("start_kind") == start_kind
                    and row.get("level", "base") == "base"]
            status = rows[0] if rows else {}
        state = str(status.get("status", "")).lower()
        failed = state and state not in {"success", "ok", "complete", "completed", "passed", "pass"}
        if status.get("success") is False or failed:
            reason = status.get("reason", status.get("message", status.get("failure_reason", state)))
            self.issue("replay", f"{pde}/{model}/{hypothesis}/{start_kind}: {reason}", [f"{stem}.json", "replay_metrics.csv"])
            self.replay_cache[key] = None
            return None
        data = self.read_npz(f"{stem}.npz", ("x", "t", "u"), "replay")
        self.replay_cache[key] = data
        return data

    def save(self, fig: Any, name: str, panel: str, title: str, sources: list[str],
             *, limits: list[str] | None = None, details: dict[str, Any] | None = None) -> None:
        fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=10, fontweight="bold")
        fig.text(0.01, 0.01, PILOT_NOTE, ha="left", va="bottom", fontsize=6.8, color="#555555")
        fig.tight_layout(rect=(0, 0.05, 1, 0.94), pad=1.0)
        sources = sorted(set(resolved for source in sources + ["config.json", "provenance.json"]
                             for resolved in self.source_aliases.get(source, [source])))
        hashes = {}
        for relative in sources:
            path = self.root / relative
            if path.is_file():
                if relative not in self.hashes:
                    digest = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    self.hashes[relative] = digest.hexdigest()
                hashes[relative] = self.hashes[relative]
        plot_arrays, artist_map = _saved_plot_arrays(fig)
        data_path = f"figures/{name}_plot_data.npz"
        np.savez_compressed(self.root / data_path, **plot_arrays)
        paths = [data_path]
        try:
            for suffix in ("svg", "png"):
                relative = f"figures/{name}.{suffix}"
                metadata = {"Date": None} if suffix == "svg" else None
                fig.savefig(self.root / relative, dpi=300, facecolor="white", metadata=metadata)
                paths.append(relative)
        finally:
            plt.close(fig)
        self.figures.append({
            "panel": panel, "name": name, "files": paths, "content": title,
            "source_paths": sources, "source_sha256": hashes, "limits": limits or [],
            "details": details or {}, "caption": PILOT_NOTE,
            "plot_data": {"path": data_path, "axis_artist_map": artist_map,
                          "description": "Exact arrays passed to plotted lines, point collections and field meshes; no model evaluation."},
        })

    def guarded(self, panel: str, action: Callable[[], None]) -> None:
        old = set(plt.get_fignums())
        try:
            action()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            self.issue(panel, f"Panel could not be drawn from the available data: {error}")
        finally:
            for number in set(plt.get_fignums()) - old:
                plt.close(number)


def _field_image(ax: Any, fields: dict[str, np.ndarray], values: np.ndarray, vmin: float,
                 vmax: float, *, error: bool = False) -> Any:
    artist = ax.pcolormesh(fields["x"], np.asarray(fields["t"]) / _time_horizon(fields), values,
                          shading="nearest", cmap="RdBu_r" if error else "viridis", vmin=vmin, vmax=vmax,
                          rasterized=True)
    ax.set_xlabel("Position x / L")
    ax.set_ylabel("Time t / T")
    x = np.asarray(fields["x"])
    if len(x) > 1:
        ax.set_xlim(float(x[0]), float(x[0] + len(x) * (x[1] - x[0])))
    ax.set_ylim(float(fields["t"][0]) / _time_horizon(fields), 1)
    return artist


def _a1(run: _PlotRun) -> None:
    data = run.fields["burgers"]
    if not data:
        run.issue("A1", "No Burgers fields are available")
        return
    reference = next(iter(data.values()))
    all_values = [reference["exact"]] + [values["u"] for values in data.values()]
    low = min(float(np.min(values)) for values in all_values)
    high = max(float(np.max(values)) for values in all_values)
    bound = max(float(np.max(np.abs(values["u"] - values["exact"]))) for values in data.values())
    bound = max(bound, np.finfo(float).eps)
    fig = plt.figure(figsize=(8.1, 4.8))
    grid = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 1, 0.06))
    axes = np.array([[fig.add_subplot(grid[row, column]) for column in range(4)] for row in range(2)])
    image = _field_image(axes[0, 0], reference, reference["exact"], low, high)
    axes[0, 0].set_title("Analytic reference")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.05, 0.72, "Solution: u\nError: u − exact\n\nShared field scale\nSymmetric error scale",
                    transform=axes[1, 0].transAxes, fontsize=7, va="top")
    error_image = None
    for column, model in enumerate(MODELS, 1):
        if model not in data:
            for row in (0, 1):
                axes[row, column].text(0.5, 0.5, "Missing saved field", ha="center", transform=axes[row, column].transAxes)
            continue
        values = data[model]
        _field_image(axes[0, column], values, values["u"], low, high)
        error_image = _field_image(axes[1, column], values, values["u"] - values["exact"], -bound, bound, error=True)
        axes[0, column].set_title(LABELS[model], color=COLORS[model])
        axes[0, column].set_ylabel("")
        axes[0, column].tick_params(labelleft=False)
        if column > 1:
            axes[1, column].set_ylabel("")
            axes[1, column].tick_params(labelleft=False)
    fig.colorbar(image, cax=fig.add_subplot(grid[0, 4]), label="u (U)")
    if error_image is not None:
        fig.colorbar(error_image, cax=fig.add_subplot(grid[1, 4]), label="Error (U)")
    run.save(fig, "A1_fields", "A1", "A1  Burgers solution and pointwise error",
             [f"burgers/{model}/fields.npz" for model in data],
             details={"solution_range": [low, high], "symmetric_error_range": [-bound, bound]})


def _a2(run: _PlotRun) -> None:
    data = run.trajectories["burgers"]
    keys = ("mass", "mass_balance_defect", "energy_balance_defect")
    labels = ("Mass m (U L)", "Mass-balance defect (U L)", "Energy-balance defect (U² L)")
    if not data:
        run.issue("A2", "No Burgers trajectories are available")
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    for ax, key, label in zip(axes, keys, labels):
        for model, values in data.items():
            if key not in values:
                run.issue("A2", f"Missing {key}", [f"burgers/{model}/trajectories.npz"])
                continue
            _line(ax, values["t"] / max(float(values["t"][-1]), 1e-15), values[key], model)
        ax.set_xlabel("Time t / T")
        ax.set_ylabel(label)
        if key != "mass":
            ax.axhline(0, color="#AAAAAA", lw=0.6)
    axes[0].legend(frameon=False, loc="best")
    run.save(fig, "A2_physics", "A2", "A2  Burgers mass and original-equation balance defects",
             [f"burgers/{model}/trajectories.npz" for model in data],
             limits=["Stored absolute trajectories and defects use their original t=0 reference; forcing is retained."])


def _a3(run: _PlotRun) -> None:
    rows = [row for row in run.metrics if row.get("pde") == "burgers" and row.get("model") in MODELS]
    if not rows:
        run.issue("A3", "No Burgers metric rows are available", ["metrics.csv"])
        return
    keys = ("mse_to_teacher", "mse_to_exact")
    x_key = next((key for key in keys if any(np.isfinite(_number(row.get(key))) for row in rows)), None)
    y_key = next((key for key in ("pde_residual_mse", "residual_mse", "pde_mse")
                  if any(np.isfinite(_number(row.get(key))) for row in rows)), None)
    if x_key is None or y_key is None:
        run.issue("A3", "Required output-MSE/PDE-residual metric columns are unavailable", ["metrics.csv"])
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    plotted = []
    for row in rows:
        model = row["model"]
        x, y = _number(row.get(x_key)), _number(row.get(y_key))
        if not np.isfinite(x + y):
            run.issue("A3", f"{model}: missing/nonfinite {x_key} or {y_key}", ["metrics.csv"])
            continue
        ax.scatter(x, y, color=COLORS[model], marker=MODEL_MARKERS[model], s=44, zorder=3,
                   label=LABELS[model], edgecolor="white", linewidth=0.5, clip_on=False)
        ax.annotate(LABELS[model], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=7)
        plotted.append({"model": model, "x": x, "y": y})
    if not plotted:
        raise ValueError("There are no finite scatter points")
    x_scale = _axis_scale(ax, [row["x"] for row in plotted], "x")
    y_scale = _axis_scale(ax, [row["y"] for row in plotted], "y")
    ax.set_xlabel("Output MSE to FP32 (U²)" if x_key == "mse_to_teacher" else "Output MSE to analytic reference (U²)")
    ax.set_ylabel("Original-PDE residual MSE (U² / T²)")
    note = f"x: {x_scale['scale']}; y: {y_scale['scale']}. Original values retained."
    ax.text(0, -0.25, note, transform=ax.transAxes, fontsize=7, color="#555555")
    run.save(fig, "A3_scatter", "A3", "A3  Burgers output error versus physical residual", ["metrics.csv"],
             limits=["A single teacher and two quantized configurations do not establish an MSE-matched pair.", note],
             details={"x_metric": x_key, "y_metric": y_key, "x_axis": x_scale, "y_axis": y_scale, "points": plotted})


def _b1(run: _PlotRun) -> None:
    data = {model: values for model, values in run.trajectories["heat"].items() if "modal_coefficients" in values}
    if not data:
        run.issue("B1", "No heat modal coefficients are available")
        return
    floor = _number(run.config.get("diagnostics", {}).get("modal_amplitude_floor", 1e-8))
    if not np.isfinite(floor) or floor < 0:
        floor = 1e-8
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for column, mode in enumerate((1, 2)):
        for model, values in data.items():
            coefficients = values["modal_coefficients"]
            if coefficients.shape[0] != len(values["t"]) or coefficients.shape[1] <= mode:
                run.issue("B1", f"{model}: modal coefficient shape does not contain mode {mode}")
                continue
            coefficient = coefficients[:, mode]
            amplitude = np.abs(coefficient)
            phase = np.unwrap(np.angle(coefficient))
            phase = np.where(amplitude > floor, phase, np.nan)
            time = values["t"] / max(float(values["t"][-1]), 1e-15)
            _line(axes[0, column], time, amplitude, model)
            _line(axes[1, column], time, phase, model)
        axes[0, column].set_title(f"Mode m = {mode}", pad=20)
        axes[0, column].set_ylabel("|ûₘ| (U)")
        axes[1, column].set_ylabel("Unwrapped phase (rad)")
        for row in (0, 1):
            axes[row, column].set_xlabel("Time t / T")
            _split_lines(axes[row, column], labels=row == 0)
            axes[row, column].set_xlim(0, 1)
    axes[0, 0].legend(frameon=False)
    run.save(fig, "B1_modes", "B1", "B1  Heat modal amplitude and phase",
             [f"heat/{model}/trajectories.npz" for model in data],
             limits=[f"Phase is hidden when |ûₘ| ≤ {floor:g}; saved data are unchanged. No modal slope is fitted.",
                     "Modal coefficients follow the saved normalized-rFFT convention; these are coefficient magnitudes, not twice their magnitude."])


def _b2(run: _PlotRun) -> None:
    data = run.equations.get("heat", {})
    teacher = data.get("fp32", {})
    if not teacher:
        run.issue("B2", "Heat FP32 equation coefficients are unavailable", ["identified_equations.json"])
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2))
    points = []
    for ax, coefficient, unit in zip(axes, ("nu", "c1", "c3"), ("L² / T", "L / T", "L³ / T")):
        for index, hypothesis in enumerate(HYPOTHESES):
            base = _number(teacher.get(hypothesis, {}).get("coefficients", {}).get(coefficient))
            values = []
            for model in MODELS:
                value = _number(data.get(model, {}).get(hypothesis, {}).get("coefficients", {}).get(coefficient))
                delta = value - base
                values.append(delta)
                if np.isfinite(delta):
                    points.append({"model": model, "hypothesis": hypothesis, "coefficient": coefficient, "delta_to_fp32": delta})
                else:
                    run.issue("B2", f"Missing comparable {model}/{hypothesis}/{coefficient}", ["identified_equations.json"])
            ax.plot(np.arange(len(MODELS)) + (index - 1) * 0.13, values, ls="none", marker=H_MARKERS[hypothesis],
                    color=H_COLORS[hypothesis], markersize=4, label=hypothesis)
        ax.axhline(0, color=H_COLORS["H0"], ls="--", lw=0.7)
        ax.set_xticks(range(len(MODELS)), ["FP32", "MinMax", "Output-PTQ"], rotation=20)
        ax.set_ylabel(f"Δ{coefficient} to FP32 ({unit})")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    axes[0].legend(frameon=False, ncol=3, fontsize=6.5)
    run.save(fig, "B2_coefficients", "B2", "B2  Heat effective coefficients relative to the same-hypothesis FP32 fit",
             ["identified_equations.json"], limits=["Each coefficient is compared with the FP32 coefficient under the same hypothesis; no uniqueness or uncertainty is inferred."],
             details={"points": points})


def _replay_comparison(run: _PlotRun, pde: str, model: str, panel: str) -> None:
    fields = run.fields[pde].get(model)
    if fields is None:
        run.issue(panel, f"Missing target field for {pde}/{model}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    _line(axes[0], fields["x"], fields["u"][-1], model, label=f"Target: {LABELS[model]}")
    sources = [f"{pde}/{model}/fields.npz", "replay_metrics.csv"]
    failures, errors = [], []
    horizon = _time_horizon(fields)
    for hypothesis in HYPOTHESES:
        replay = run.replay(pde, model, hypothesis)
        if replay is None:
            failures.append(hypothesis)
            continue
        target = _target_on_replay_grid(fields, replay)
        _line(axes[0], replay["x"], replay["u"][-1], hypothesis, hypothesis=True)
        mse = np.square(replay["u"] - target).mean(axis=1)
        _line(axes[1], replay["t"] / horizon, mse, hypothesis, hypothesis=True)
        errors.extend(mse.tolist())
        sources.append(f"{pde}/{model}/replays/base_matched_{hypothesis}.npz")
    axes[0].set_xlabel("Position x / L")
    axes[0].set_ylabel("u at t = T (U)")
    axes[0].legend(frameon=False, fontsize=6.5)
    axes[1].set_xlabel("Time t / T")
    axes[1].set_ylabel("Spatial mean squared error to target (U²)")
    axes[1].set_xlim(0.4, 1)
    axes[1].axvspan(0.6, 1, color="#777777", alpha=0.075)
    axes[1].axvline(0.6, color="#888888", lw=0.7, ls=":")
    scale = _axis_scale(axes[1], errors)
    axes[1].set_title(f"Common t₀ = 0.4T; test t > 0.6T · {scale['scale']}", fontsize=8)
    if failures:
        axes[1].text(0.02, 0.98, "Unavailable/failed: " + ", ".join(failures), transform=axes[1].transAxes,
                     ha="left", va="top", fontsize=7, color="#8B3030")
    stem = "B3_replay" if pde == "heat" else "C2_errors"
    run.save(fig, f"{stem}_{model}", panel, f"{panel}  {pde.capitalize()} independent replay — {LABELS[model]}", sources,
             limits=["All available H0/H1/H2 matched-start replays are shown; the target is never queried during integration.",
                     "Saved target values are interpolated only in time if replay output times differ; no extrapolation is used."],
             details={"model": model, "start_kind": "matched", "level": "base", "missing_hypotheses": failures,
                      "error_axis": scale})


def _b4(run: _PlotRun) -> None:
    rows = [row for row in run.replay_metrics if row.get("pde") == "heat" and row.get("level", "base") == "base"
            and row.get("model") in MODELS and row.get("hypothesis") in HYPOTHESES]
    if not rows:
        run.issue("B4", "No heat replay metric rows are available", ["replay_metrics.csv"])
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5))
    plotted, unavailable = [], []
    for row_index, start_kind in enumerate(("matched", "physical")):
        values = []
        for h_index, hypothesis in enumerate(HYPOTHESES):
            for model_index, model in enumerate(MODELS):
                case = next((row for row in rows if row.get("model") == model and row.get("hypothesis") == hypothesis
                             and row.get("start_kind") == start_kind), None)
                x = model_index + (h_index - 1) * 0.17
                if case is None:
                    unavailable.append(f"{start_kind}: {model}/{hypothesis} missing")
                    axes[row_index, 0].text(x, 0.04, f"{hypothesis} missing", rotation=90,
                                            transform=axes[row_index, 0].get_xaxis_transform(), color="#8B3030", fontsize=6.5)
                    continue
                mse, improvement = _number(case.get("test_mse")), _number(case.get("improvement_vs_H0"))
                status = str(case.get("status", "")).lower()
                okay = status in {"", "success", "ok", "complete", "completed", "passed", "pass"}
                if not okay or not np.isfinite(mse):
                    unavailable.append(f"{start_kind}: {model}/{hypothesis} {status or 'no finite error'}")
                    axes[row_index, 0].text(x, 0.04, f"{hypothesis} failed", rotation=90,
                                            transform=axes[row_index, 0].get_xaxis_transform(), color="#8B3030", fontsize=6.5)
                    continue
                axes[row_index, 0].scatter(x, mse, color=H_COLORS[hypothesis], marker=H_MARKERS[hypothesis], s=24,
                                          label=hypothesis if model_index == 0 else None)
                values.append(mse)
                interpretable = str(case.get("improvement_interpretable", "true")).lower() not in {"false", "0", "no"}
                if np.isfinite(improvement) and interpretable:
                    axes[row_index, 1].scatter(x, improvement, color=H_COLORS[hypothesis], marker=H_MARKERS[hypothesis], s=24)
                else:
                    unavailable.append(f"{start_kind}: {model}/{hypothesis} improvement undefined or below declared denominator floor")
                    axes[row_index, 1].text(x, 0.04, f"{hypothesis} N/A", rotation=90,
                                            transform=axes[row_index, 1].get_xaxis_transform(), color="#8B3030", fontsize=6.5)
                plotted.append({"model": model, "hypothesis": hypothesis, "start_kind": start_kind,
                                "test_mse": mse, "improvement_vs_H0": improvement,
                                "improvement_interpretable": interpretable})
        scale = _axis_scale(axes[row_index, 0], values)
        axes[row_index, 0].set_ylabel("Test MSE to target (U²)")
        axes[row_index, 1].set_ylabel("1 − D(H) / D(H0)")
        axes[row_index, 1].axhline(0, color="#888888", lw=0.7)
        title = "Matched target initial state at 0.4T" if start_kind == "matched" else "Physical initial condition at t = 0"
        axes[row_index, 0].set_title(f"{title}\nError axis: {scale['scale']}", fontsize=8)
        axes[row_index, 1].set_title("Negative improvement is retained", fontsize=8)
        for ax in axes[row_index]:
            ax.set_xticks(range(len(MODELS)), ["FP32", "MinMax", "Output-PTQ"])
    axes[0, 0].legend(frameon=False, ncol=3)
    if unavailable:
        run.issue("B4", "; ".join(unavailable), ["replay_metrics.csv"])
        fig.text(0.01, 0.06, "Unavailable/failed cases are retained in the catalog; no zero-valued errors are substituted.",
                 fontsize=7, color="#8B3030")
    run.save(fig, "B4_errors", "B4", "B4  Heat held-out replay errors and improvement", ["replay_metrics.csv"],
             limits=["All base-resolution configurations are retained, including failed cases and undefined improvement ratios.",
                     "Matched and physical initial conditions are separate comparisons; neither is a replicate.",
                     "Ratios marked uninterpretable by the saved denominator-floor check are not plotted as valid estimates; their raw values remain in catalog details."],
             details={"points": plotted, "unavailable": unavailable})


def _c1(run: _PlotRun, model: str) -> None:
    fields = run.fields["burgers"].get(model)
    if fields is None:
        run.issue("C1", f"Missing Burgers target {model}")
        return
    horizon = _time_horizon(fields)
    keep = fields["t"] >= 0.4 * horizon - 1e-10
    target = {**fields, "t": fields["t"][keep], "u": fields["u"][keep]}
    replays = {hypothesis: run.replay("burgers", model, hypothesis) for hypothesis in HYPOTHESES}
    values = [target["u"]] + [item["u"] for item in replays.values() if item is not None]
    low, high = min(float(np.min(item)) for item in values), max(float(np.max(item)) for item in values)
    fig = plt.figure(figsize=(7.2, 5.1))
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 0.055))
    axes = np.array([[fig.add_subplot(grid[row, column]) for column in range(2)] for row in range(2)])
    artist = _field_image(axes.flat[0], target, target["u"], low, high)
    axes.flat[0].set_title(f"Target: {LABELS[model]}", color=COLORS[model])
    sources = [f"burgers/{model}/fields.npz", "replay_metrics.csv"]
    for index, hypothesis in enumerate(HYPOTHESES, 1):
        ax = axes.flat[index]
        replay = replays[hypothesis]
        ax.set_title(hypothesis, color=H_COLORS[hypothesis])
        if replay is None:
            ax.axis("off")
            ax.text(0.5, 0.5, "Replay unavailable or failed\nSee figure catalog / solver status", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            continue
        artist = _field_image(ax, replay, replay["u"], low, high)
        ax.axhline(0.6, color="white", ls="--", lw=0.9)
        sources.append(f"burgers/{model}/replays/base_matched_{hypothesis}.npz")
    fig.colorbar(artist, cax=fig.add_subplot(grid[:, 2]), label="u (U); shared range")
    run.save(fig, f"C1_fields_{model}", "C1", f"C1  Burgers matched-start replay fields — {LABELS[model]}", sources,
             limits=["White dashed line marks the start of final testing; all replays start at the same target state at 0.4T."],
             details={"model": model, "solution_range": [low, high]})


def _c3(run: _PlotRun, model: str) -> None:
    fields = run.fields["burgers"].get(model)
    target = run.trajectories["burgers"].get(model)
    if fields is None or target is None:
        run.issue("C3", f"Missing Burgers fields/trajectories for {model}")
        return
    nu0 = _number(run.equations.get("burgers", {}).get(model, {}).get("H0", {}).get("coefficients", {}).get("nu"))
    horizon = _time_horizon(fields)
    start = 0.4 * horizon
    diagnostics = {}
    sources = [f"burgers/{model}/fields.npz", f"burgers/{model}/trajectories.npz", "identified_equations.json", "replay_metrics.csv"]
    for hypothesis in HYPOTHESES:
        replay = run.replay("burgers", model, hypothesis)
        if replay is None:
            continue
        try:
            forcing = _target_on_replay_grid(fields, replay, "forcing")
            diagnostics[hypothesis] = _replay_physics(replay, forcing, nu0)
            sources.append(f"burgers/{model}/replays/base_matched_{hypothesis}.npz")
        except (ValueError, KeyError) as error:
            run.issue("C3", f"{model}/{hypothesis}: {error}")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9))
    keys = ("mass", "energy", "mass_balance_defect", "energy_balance_defect")
    labels = ("Mass (U L)", "Energy (U² L)", "Mass-balance defect from t₀ (U L)", "Energy-balance defect from t₀ (U² L)")
    keep = target["t"] >= start - 1e-10
    for ax, key, label in zip(axes.flat, keys, labels):
        if key in target:
            values = target[key][keep]
            if key.endswith("defect"):
                values = values - np.interp(start, target["t"], target[key])
            _line(ax, target["t"][keep] / horizon, values, model, label=f"Target: {LABELS[model]}")
        else:
            run.issue("C3", f"Missing saved target {key}", [f"burgers/{model}/trajectories.npz"])
        for hypothesis, item in diagnostics.items():
            _line(ax, item["t"] / horizon, item[key], hypothesis, hypothesis=True)
        ax.set_xlabel("Time t / T")
        ax.set_ylabel(label)
        ax.set_xlim(0.4, 1)
        ax.axvspan(0.6, 1, color="#777777", alpha=0.075)
        if key.endswith("defect"):
            ax.axhline(0, color="#AAAAAA", lw=0.6)
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    fig.text(0.01, 0.035, "Balance derivatives: target AD; replay Fourier. A target periodic seam can affect their difference.",
             fontsize=6.5, color="#555555")
    limits = ["Absolute mass/energy remain visible. Balance integrals alone are rebased at the common matched start t₀=0.4T.",
              "Original H0 viscosity and saved original forcing are used for every hypothesis; no forcing is regenerated.",
              "Replay u_x is computed by a Fourier derivative of saved periodic fields; integrals use trapezoids in time. Target defects use saved network AD diagnostics.",
              "A target boundary seam can produce a mismatch between network AD derivatives and periodic Fourier derivatives; original boundary diagnostics must accompany interpretation."]
    run.save(fig, f"C3_balance_{model}", "C3", f"C3  Burgers physical observables under replay — {LABELS[model]}", sources,
             limits=limits, details={"model": model, "original_nu": nu0, "start_kind": "matched"})
    if "modal_energy" not in target:
        run.issue("C3", f"Missing target modal_energy for {model}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    scales = []
    for ax, fraction in zip(axes, (0.6, 1.0)):
        index = int(np.argmin(np.abs(target["t"] - fraction * horizon)))
        target_energy = target["modal_energy"][index]
        modes = np.arange(len(target_energy))
        _line(ax, modes, target_energy, model, label=f"Target: {LABELS[model]}")
        energies = target_energy.tolist()
        for hypothesis, item in diagnostics.items():
            index = int(np.argmin(np.abs(item["t"] - fraction * horizon)))
            energy = item["modal_energy"][index]
            _line(ax, np.arange(len(energy)), energy, hypothesis, hypothesis=True)
            energies.extend(energy.tolist())
        scales.append(_axis_scale(ax, energies))
        ax.set_xlabel("Fourier mode m (all resolved modes)")
        ax.set_ylabel("One-sided modal energy (U² L)")
        ax.set_title(f"t / T = {fraction:g} · {scales[-1]['scale']}")
    axes[0].legend(frameon=False, fontsize=6.5)
    run.save(fig, f"C3_spectrum_{model}", "C3", f"C3  Burgers complete resolved spectra — {LABELS[model]}", sources,
             limits=["All resolved modes, including the mean and Nyquist mode, are retained. No spectral band is selected for favorable behavior.",
                     "Replay one-sided modal energies sum to 0.5 integral(u² dx); zero values trigger symlog without changing data."],
             details={"model": model, "energy_axes": scales})


def make_figures(run_dir: Path) -> list[str]:
    """Create available pilot panels, returning paths relative to ``run_dir``.

    A partial run is valid input. The catalog lists missing panels and inputs;
    consumers must inspect ``complete_panel_families`` and coverage before
    treating the complete A/B/C figure set as available.
    """
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pilot run directory does not exist: {root}")
    (root / "figures").mkdir(parents=True, exist_ok=True)
    run = _PlotRun(root)
    with plt.rc_context(STYLE):
        run.prepare()
        for panel, action in (("A1", _a1), ("A2", _a2), ("A3", _a3), ("B1", _b1), ("B2", _b2), ("B4", _b4)):
            run.guarded(panel, lambda action=action: action(run))
        for model in MODELS:
            run.guarded("B3", lambda model=model: _replay_comparison(run, "heat", model, "B3"))
            run.guarded("C1", lambda model=model: _c1(run, model))
            run.guarded("C2", lambda model=model: _replay_comparison(run, "burgers", model, "C2"))
            run.guarded("C3", lambda model=model: _c3(run, model))
    available = sorted({item["panel"] for item in run.figures})
    missing = [panel for panel in PANEL_IDS if panel not in available]
    expected_names = ["A1_fields", "A2_physics", "A3_scatter", "B1_modes", "B2_coefficients", "B4_errors"]
    expected_names += [f"{prefix}_{model}" for model in MODELS
                       for prefix in ("B3_replay", "C1_fields", "C2_errors", "C3_balance", "C3_spectrum")]
    actual_names = {item["name"] for item in run.figures}
    missing_names = [name for name in expected_names if name not in actual_names]
    catalog = {
        "schema_version": 1, "experiment_id": root.name, "caption": PILOT_NOTE,
        "input_scope": "Only saved NPZ/CSV/JSON files inside this run directory; no model imports or inference.",
        "plotting_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "output_formats": {"svg": "vector text and lines; field meshes rasterized", "png_dpi": 300},
        "complete_panel_families": not missing, "available_panel_families": available, "missing_panel_families": missing,
        "complete_expected_panels": not missing_names, "missing_expected_panels": missing_names,
        "coverage": {pde: {"expected_models": list(MODELS), "field_models": list(run.fields[pde]),
                           "trajectory_models": list(run.trajectories[pde])} for pde in ("heat", "burgers")},
        "figures": run.figures, "issues": run.issues,
        "limitations": ["One teacher artifact per PDE; no independent-seed error bars or significance tests.",
                        "Legacy Burgers seed is not verified.",
                        "Fine/tight solver and grid checks remain in the run data; base-resolution plots do not certify convergence.",
                        "Unavailable and failed replays are documented, never replaced with zeros or generated observations."],
    }
    catalog_path = root / "figures" / "figure_catalog.json"
    catalog_path.write_text(json.dumps(_json_safe(catalog), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return [path for item in run.figures for path in item["files"]] + ["figures/figure_catalog.json"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot saved E1--E3 pilot data without inference or training.")
    parser.add_argument("run_dir", type=Path)
    arguments = parser.parse_args()
    for relative_path in make_figures(arguments.run_dir):
        print(relative_path)
