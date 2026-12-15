import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
PLOTS_DIR = BENCH_DIR / "plots"

COLORS = {
    "eager": "#bfd6dc",
    "scripted": "#458899",
    "compiled": "#234750",
    "router": "#67d78c",
    "fixed": "#000000",
    "continuous": "#67d78c",
    "chunk_2": "#458899",
    "chunk_1": "#234750",
    "edge": "#234750",
}

LIGHT_COLORS = {"#bfd6dc", "#67d78c", "#ffffff"}


def _edge(color: str) -> str:
    return COLORS["edge"] if color in LIGHT_COLORS else "white"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _load_csv(filename: str) -> Optional[List[Dict[str, str]]]:
    path = RESULTS_DIR / filename
    if not path.exists():
        print(f"Skipping {filename} (not found at {path})")
        return None
    with path.open("r", newline="") as file:
        return list(csv.DictReader(file))


def _timing(row: Dict[str, str], prefix: str, metric: str) -> Tuple[float, float]:
    """Return (value_ms, error_ms) for either mean +/- std or median."""
    if metric == "median":
        key = f"{prefix}_median_ms"
        if key in row and row[key] != "":
            return float(row[key]), 0.0
    value = float(row[f"{prefix}_ms"])
    std_key = f"{prefix}_std_ms"
    error = float(row[std_key]) if (metric == "mean" and std_key in row and row[std_key] != "") else 0.0
    return value, error


def _annotate(
    ax: plt.Axes,
    bars: Any,
    values: List[float],
    offset: float = 0.025,
    fontsize: float = 9.5,
) -> None:
    """Place crisp value labels above bars without colliding with reference lines."""
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.88}
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:.2f}x",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#000000",
            bbox=box,
            zorder=4,
        )


def _save(fig: plt.Figure, filename: str) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / filename
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {out}")
    return out


def plot_sequential(metric: str) -> None:
    rows = _load_csv("sequential.csv")
    if not rows:
        return

    inf_rows = [r for r in rows if r["mode"] == "inference"]
    train_rows = [r for r in rows if r["mode"] == "training"]
    configs = [r["config"] for r in inf_rows]
    x = np.arange(len(configs))
    width = 0.2

    # Figure 1: Inference and Training latency side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    series = [
        ("Eager Py", "eager", COLORS["eager"]),
        ("Scripted Py", "scripted_py", COLORS["scripted"]),
        ("Compiled Py", "compiled_py", COLORS["compiled"]),
        ("FLB-Router", "router", COLORS["router"]),
    ]

    for ax, subset, title in [
        (axes[0], inf_rows, "Sequential Wavefront Inference Latency"),
        (axes[1], train_rows, "Sequential Wavefront Training (BPTT) Latency"),
    ]:
        for idx, (label, prefix, color) in enumerate(series):
            values, errors = zip(*[_timing(r, prefix, metric) for r in subset])
            offset = (idx - 1.5) * width
            yerr = errors if metric == "mean" else None
            ax.bar(
                x + offset,
                values,
                width,
                yerr=yerr,
                capsize=2.5,
                label=label,
                color=color,
                edgecolor=_edge(color),
                linewidth=0.9,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=20, ha="right")
        ax.set_ylabel(f"Latency ({metric}, ms)")
        ax.set_axisbelow(True)

    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "sequential_latency.png")

    # Figure 2: Speedups and Training Peak VRAM
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    inf_scripted = [_timing(r, "scripted_py", metric)[0] / _timing(r, "router", metric)[0] for r in inf_rows]
    inf_compiled = [_timing(r, "compiled_py", metric)[0] / _timing(r, "router", metric)[0] for r in inf_rows]
    train_scripted = [_timing(r, "scripted_py", metric)[0] / _timing(r, "router", metric)[0] for r in train_rows]
    train_compiled = [_timing(r, "compiled_py", metric)[0] / _timing(r, "router", metric)[0] for r in train_rows]

    scripted_bars = axes[0].bar(
        x - 1.5 * width,
        inf_scripted,
        width,
        label="Inf vs Scripted",
        color=COLORS["scripted"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    compiled_bars = axes[0].bar(
        x - 0.5 * width,
        inf_compiled,
        width,
        label="Inf vs Compiled",
        color=COLORS["router"],
        edgecolor=COLORS["edge"],
        linewidth=0.9,
        zorder=3,
    )
    axes[0].bar(
        x + 0.5 * width,
        train_scripted,
        width,
        label="Train vs Scripted",
        color=COLORS["eager"],
        hatch="//",
        edgecolor=COLORS["edge"],
        linewidth=0.8,
        zorder=3,
    )
    axes[0].bar(
        x + 1.5 * width,
        train_compiled,
        width,
        label="Train vs Compiled",
        color="#ffffff",
        hatch="//",
        edgecolor=COLORS["edge"],
        linewidth=0.9,
        zorder=3,
    )
    _annotate(axes[0], scripted_bars, inf_scripted, offset=0.03, fontsize=8.5)
    _annotate(axes[0], compiled_bars, inf_compiled, offset=0.03, fontsize=8.5)
    axes[0].axhline(1.0, color="#000000", linestyle="--", linewidth=1.1, zorder=2)

    peak = max(inf_scripted + inf_compiled + train_scripted + train_compiled)
    axes[0].set_ylim(0.0, max(2.0, peak * 1.28))
    axes[0].set_title("FLB-Router Speedup (> 1.0x is Faster)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=20, ha="right")
    axes[0].set_ylabel("Speedup Factor (x)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=10)
    axes[0].set_axisbelow(True)

    width = 0.26
    scripted = [float(r["scripted_vram_mb"]) for r in train_rows]
    compiled = [float(r["compiled_vram_mb"]) for r in train_rows]
    router = [float(r["router_vram_mb"]) for r in train_rows]

    axes[1].bar(
        x - width,
        scripted,
        width,
        label="Scripted Py (Train)",
        color=COLORS["scripted"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    axes[1].bar(
        x,
        compiled,
        width,
        label="Compiled Py (Train)",
        color=COLORS["compiled"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    axes[1].bar(
        x + width,
        router,
        width,
        label="FLB-Router (Train)",
        color=COLORS["router"],
        edgecolor=COLORS["edge"],
        linewidth=0.9,
        zorder=3,
    )
    axes[1].set_title("Training Peak Allocated VRAM (BPTT)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=20, ha="right")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "sequential_speedup_vram.png")


def plot_jepa(metric: str) -> None:
    rows = _load_csv("jepa_training.csv")
    if not rows:
        return

    configs: List[str] = []
    for row in rows:
        if row["config"] not in configs:
            configs.append(row["config"])

    lookup = {(r["config"], r["mode"]): r for r in rows}
    x = np.arange(len(configs))

    # Figure 3: Continuous baseline comparison + chunk-size pipeline scaling
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    width = 0.2
    series = [
        ("Eager Py", "eager", COLORS["eager"]),
        ("Scripted Py", "scripted_py", COLORS["scripted"]),
        ("Compiled Py", "compiled_py", COLORS["compiled"]),
        ("FLB-Router", "router", COLORS["router"]),
    ]

    for idx, (label, prefix, color) in enumerate(series):
        values, errors = zip(*[_timing(lookup[(c, "continuous")], prefix, metric) for c in configs])
        offset = (idx - 1.5) * width
        yerr = errors if metric == "mean" else None
        axes[0].bar(
            x + offset,
            values,
            width,
            yerr=yerr,
            capsize=2.5,
            label=label,
            color=color,
            edgecolor=_edge(color),
            linewidth=0.9,
            zorder=3,
        )

    axes[0].set_title("JEPA + MultiscaleDecoder Continuous Training (S=8)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=15, ha="right")
    axes[0].set_ylabel(f"Step Time ({metric}, ms)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    modes = [
        ("continuous", "Continuous (S=8)"),
        ("chunk_2", "Chunk 2 (4x2)"),
        ("chunk_1", "Chunk 1 (8x1)"),
    ]
    width = 0.25
    peak = 1.0
    axes[1].axhline(1.0, color="#000000", linestyle="--", linewidth=1.1, zorder=2)

    for idx, (mode, label) in enumerate(modes):
        speedups = [
            _timing(lookup[(c, mode)], "scripted_py", metric)[0]
            / _timing(lookup[(c, mode)], "router", metric)[0]
            for c in configs
        ]
        peak = max(peak, max(speedups))
        offset = (idx - 1.0) * width
        color = COLORS[mode]
        bars = axes[1].bar(
            x + offset,
            speedups,
            width,
            label=label,
            color=color,
            edgecolor=_edge(color),
            linewidth=0.9,
            zorder=3,
        )
        _annotate(axes[1], bars, speedups, offset=0.025)

    axes[1].set_title("Wavefront Overlap Gain vs Chunk Size (Router vs Scripted)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=15, ha="right")
    axes[1].set_ylabel("Speedup vs Scripted Python (x)")
    axes[1].set_ylim(0.75, max(1.6, peak + 0.25))
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "jepa_training_baselines.png")

    # Figure 4: Chunking Speed vs VRAM tradeoff on FLB-Router
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    for idx, (mode, label) in enumerate(modes):
        times, errors = zip(*[_timing(lookup[(c, mode)], "router", metric) for c in configs])
        vrams = [float(lookup[(c, mode)]["router_vram_mb"]) for c in configs]
        offset = (idx - 1.0) * width
        color = COLORS[mode]
        yerr = errors if metric == "mean" else None

        axes[0].bar(
            x + offset,
            times,
            width,
            yerr=yerr,
            capsize=2.5,
            label=label,
            color=color,
            edgecolor=_edge(color),
            linewidth=0.9,
            zorder=3,
        )
        axes[1].bar(
            x + offset,
            vrams,
            width,
            label=label,
            color=color,
            edgecolor=_edge(color),
            linewidth=0.9,
            zorder=3,
        )

    axes[0].set_title("FLB-Router Step Time by Chunk Size")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=15, ha="right")
    axes[0].set_ylabel(f"Step Time ({metric}, ms)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    axes[1].set_title("FLB-Router Peak VRAM by Chunk Size")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=15, ha="right")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "jepa_chunking_tradeoff.png")


def plot_convergence(metric: str) -> None:
    rows = _load_csv("convergence.csv")
    if not rows:
        return

    configs: List[str] = []
    for row in rows:
        if row["config"] not in configs:
            configs.append(row["config"])

    # Figure 5: 2x3 line chart (Inference top row, Training bottom row)
    fig, axes = plt.subplots(2, len(configs), figsize=(15, 8.2), sharex=True)
    if len(configs) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    lines = [
        ("Eager Sync", "eager_sync", COLORS["compiled"], ":", "o", 0.45),
        ("Scripted Sync", "scripted_sync", COLORS["scripted"], "-.", "s", 1.0),
        ("Compiled Sync", "compiled_sync", COLORS["compiled"], "-", "^", 1.0),
        ("Router Fixed (12 iters)", "router_fixed", COLORS["fixed"], "--", None, 0.85),
        ("Router Async (Rollback)", "router_async", COLORS["router"], "-", "D", 1.0),
    ]

    for row_idx, mode in enumerate(["inference", "training"]):
        for col_idx, config in enumerate(configs):
            ax = axes[row_idx, col_idx]
            subset = [r for r in rows if r["config"] == config and r["mode"] == mode]
            subset.sort(key=lambda r: int(r["actual_iters"]))
            iters = [int(r["actual_iters"]) for r in subset]

            for label, prefix, color, style, marker, alpha in lines:
                values, errors = zip(*[_timing(r, prefix, metric) for r in subset])
                width = 2.8 if prefix == "router_async" else 1.8
                edge = COLORS["edge"] if prefix == "router_async" else color
                if metric == "mean" and prefix in ("router_async", "compiled_sync"):
                    ax.errorbar(
                        iters,
                        values,
                        yerr=errors,
                        label=label,
                        color=color,
                        alpha=alpha,
                        linestyle=style,
                        marker=marker,
                        markeredgecolor=edge,
                        linewidth=width,
                        capsize=3,
                        markersize=6,
                    )
                else:
                    ax.plot(
                        iters,
                        values,
                        label=label,
                        color=color,
                        alpha=alpha,
                        linestyle=style,
                        marker=marker,
                        markeredgecolor=edge,
                        linewidth=width,
                        markersize=5.5,
                    )

            if row_idx == 0:
                ax.set_title(f"{config} ({subset[0]['layers']}L)")
            if col_idx == 0:
                ax.set_ylabel(f"{mode.capitalize()} ({metric}, ms)")
            if row_idx == 1:
                ax.set_xlabel("Settling Iterations Run (out of 12)")
            ax.set_xticks(iters)
            ax.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    order = [line[0] for line in lines]
    fig.legend(
        [by_label[name] for name in order],
        order,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    _save(fig, "convergence_latency.png")

    # Figure 6: Inference speedup vs Compiled Sync + VRAM comparison (Fixed vs Async)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    regimes = ["early_3", "mid_6", "late_10", "full_12"]
    ticks = ["3/12 iters", "6/12 iters", "10/12 iters", "12/12 iters"]
    x = np.arange(len(regimes))
    width = 0.25
    palette = [COLORS["eager"], COLORS["scripted"], COLORS["router"]]

    peak = 1.0
    axes[0].axhline(1.0, color="#000000", linestyle="--", linewidth=1.1, zorder=2)

    for idx, config in enumerate(configs):
        by_regime = {r["regime"]: r for r in rows if r["config"] == config and r["mode"] == "inference"}
        speedups = [
            _timing(by_regime[regime], "compiled_sync", metric)[0]
            / _timing(by_regime[regime], "router_async", metric)[0]
            for regime in regimes
        ]
        peak = max(peak, max(speedups))
        offset = (idx - 1.0) * width
        color = palette[idx % len(palette)]
        bars = axes[0].bar(
            x + offset,
            speedups,
            width,
            label=config,
            color=color,
            edgecolor=_edge(color),
            linewidth=0.9,
            zorder=3,
        )
        _annotate(axes[0], bars, speedups, offset=0.025, fontsize=8.5)

    axes[0].set_ylim(0.0, max(1.6, peak * 1.2))
    axes[0].set_title("Inference Speedup: Router Async vs Compiled Sync")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ticks)
    axes[0].set_ylabel("Speedup vs Compiled Sync (x)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    x = np.arange(len(configs))
    width = 0.16
    inf_fixed = [
        float([r for r in rows if r["config"] == c and r["mode"] == "inference" and r["regime"] == "early_3"][0]["router_fixed_vram_mb"])
        for c in configs
    ]
    inf_async = [
        float([r for r in rows if r["config"] == c and r["mode"] == "inference" and r["regime"] == "full_12"][0]["router_async_vram_mb"])
        for c in configs
    ]
    train_fixed = [
        float([r for r in rows if r["config"] == c and r["mode"] == "training" and r["regime"] == "early_3"][0]["router_fixed_vram_mb"])
        for c in configs
    ]
    train_early = [
        float([r for r in rows if r["config"] == c and r["mode"] == "training" and r["regime"] == "early_3"][0]["router_async_vram_mb"])
        for c in configs
    ]
    train_full = [
        float([r for r in rows if r["config"] == c and r["mode"] == "training" and r["regime"] == "full_12"][0]["router_async_vram_mb"])
        for c in configs
    ]

    axes[1].bar(
        x - 2 * width,
        inf_fixed,
        width,
        label="Inf Fixed (12/12)",
        color=COLORS["eager"],
        edgecolor=COLORS["edge"],
        linewidth=0.8,
        zorder=3,
    )
    axes[1].bar(
        x - width,
        inf_async,
        width,
        label="Inf Async (Peak)",
        color="#ffffff",
        hatch="//",
        edgecolor=COLORS["edge"],
        linewidth=0.8,
        zorder=3,
    )
    axes[1].bar(
        x,
        train_fixed,
        width,
        label="Train Fixed (12/12)",
        color=COLORS["compiled"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    axes[1].bar(
        x + width,
        train_early,
        width,
        label="Train Async (Early 3/12)",
        color=COLORS["router"],
        edgecolor=COLORS["edge"],
        linewidth=0.9,
        zorder=3,
    )
    axes[1].bar(
        x + 2 * width,
        train_full,
        width,
        label="Train Async (Full 12/12)",
        color=COLORS["scripted"],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    axes[1].set_title("Convergence Peak VRAM (Fixed vs Async)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs)
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=10)
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "convergence_speedup_vram.png")


def generate_all_plots(metric: str = "mean") -> None:
    _configure_style()
    plot_sequential(metric)
    plot_jepa(metric)
    plot_convergence(metric)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FLB-Router benchmark plots from CSV results.")
    parser.add_argument(
        "--metric",
        choices=["mean", "median"],
        default="mean",
        help="Timing statistic to plot (mean includes +/- std error bars, median filters single-trial spikes).",
    )
    args = parser.parse_args()
    generate_all_plots(metric=args.metric)


if __name__ == "__main__":
    main()