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
    "eager": "#94A3B8",
    "scripted": "#F59E0B",
    "compiled": "#2563EB",
    "router": "#10B981",
    "router_fixed": "#475569",
    "continuous": "#10B981",
    "chunk_2": "#0EA5E9",
    "chunk_1": "#8B5CF6",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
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


def _get_timing(row: Dict[str, str], prefix: str, metric: str) -> Tuple[float, float]:
    """Return (value_ms, err_ms) for either mean +/- std or median."""
    if metric == "median":
        median_key = f"{prefix}_median_ms"
        if median_key in row and row[median_key] != "":
            return float(row[median_key]), 0.0
    value = float(row[f"{prefix}_ms"])
    std_key = f"{prefix}_std_ms"
    error = float(row[std_key]) if (metric == "mean" and std_key in row and row[std_key] != "") else 0.0
    return value, error


def _annotate_bars(ax: plt.Axes, bars: Any, values: List[float], offset: float = 0.022) -> None:
    """Place crisp value labels above bars without colliding with reference lines."""
    label_box = {"facecolor": "white", "edgecolor": "none", "pad": 1.1, "alpha": 0.88}
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + offset,
            f"{val:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            bbox=label_box,
            zorder=4,
        )


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {out_path}")
    return out_path


def plot_sequential(metric: str) -> None:
    rows = _load_csv("sequential.csv")
    if not rows:
        return

    gpu_name = rows[0].get("gpu", "CUDA GPU")
    inf_rows = [r for r in rows if r["mode"] == "inference"]
    train_rows = [r for r in rows if r["mode"] == "training"]
    configs = [r["config"] for r in inf_rows]
    config_x = np.arange(len(configs))
    bar_width = 0.2

    # Figure 1: Inference and Training latency side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    series = [
        ("Eager Py", "eager", COLORS["eager"]),
        ("Scripted Py", "scripted_py", COLORS["scripted"]),
        ("Compiled Py", "compiled_py", COLORS["compiled"]),
        ("FLB-Router", "router", COLORS["router"]),
    ]

    for ax, mode_rows, title in [
        (axes[0], inf_rows, "Sequential Wavefront Inference Latency"),
        (axes[1], train_rows, "Sequential Wavefront Training (BPTT) Latency"),
    ]:
        for idx, (label, prefix, color) in enumerate(series):
            vals, errs = zip(*[_get_timing(r, prefix, metric) for r in mode_rows])
            offset = (idx - 1.5) * bar_width
            yerr = errs if metric == "mean" else None
            ax.bar(
                config_x + offset,
                vals,
                bar_width,
                yerr=yerr,
                capsize=2.5,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xticks(config_x)
        ax.set_xticklabels(configs, rotation=20, ha="right")
        ax.set_ylabel(f"Latency ({metric}, ms)")
        ax.set_axisbelow(True)

    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Sequential Wavefront Benchmarks ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "sequential_latency.png")

    # Figure 2: Speedups and Peak VRAM
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    inf_vs_scripted = [_get_timing(r, "scripted_py", metric)[0] / _get_timing(r, "router", metric)[0] for r in inf_rows]
    inf_vs_compiled = [_get_timing(r, "compiled_py", metric)[0] / _get_timing(r, "router", metric)[0] for r in inf_rows]
    train_vs_scripted = [_get_timing(r, "scripted_py", metric)[0] / _get_timing(r, "router", metric)[0] for r in train_rows]
    train_vs_compiled = [_get_timing(r, "compiled_py", metric)[0] / _get_timing(r, "router", metric)[0] for r in train_rows]

    axes[0].bar(config_x - 1.5 * bar_width, inf_vs_scripted, bar_width, label="Inf vs Scripted", color="#F59E0B", zorder=3)
    axes[0].bar(config_x - 0.5 * bar_width, inf_vs_compiled, bar_width, label="Inf vs Compiled", color="#10B981", zorder=3)
    axes[0].bar(
        config_x + 0.5 * bar_width,
        train_vs_scripted,
        bar_width,
        label="Train vs Scripted",
        color="#FCD34D",
        hatch="//",
        edgecolor="#92400E",
        zorder=3,
    )
    axes[0].bar(
        config_x + 1.5 * bar_width,
        train_vs_compiled,
        bar_width,
        label="Train vs Compiled",
        color="#6EE7B7",
        hatch="//",
        edgecolor="#065F46",
        zorder=3,
    )
    axes[0].axhline(1.0, color="#1E293B", linestyle="--", linewidth=1.1, zorder=2)

    max_speedup = max(inf_vs_scripted + inf_vs_compiled + train_vs_scripted + train_vs_compiled)
    axes[0].set_ylim(0.0, max(1.95, max_speedup * 1.24))
    axes[0].set_title("FLB-Router Speedup (> 1.0x is Faster)")
    axes[0].set_xticks(config_x)
    axes[0].set_xticklabels(configs, rotation=20, ha="right")
    axes[0].set_ylabel("Speedup Factor (x)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[0].set_axisbelow(True)

    comp_inf_mb = [float(r["compiled_vram_mb"]) for r in inf_rows]
    router_inf_mb = [float(r["router_vram_mb"]) for r in inf_rows]
    comp_train_mb = [float(r["compiled_vram_mb"]) for r in train_rows]
    router_train_mb = [float(r["router_vram_mb"]) for r in train_rows]

    axes[1].bar(config_x - 1.5 * bar_width, comp_inf_mb, bar_width, label="Compiled (Inf)", color="#93C5FD", zorder=3)
    axes[1].bar(config_x - 0.5 * bar_width, router_inf_mb, bar_width, label="Router (Inf)", color="#6EE7B7", zorder=3)
    axes[1].bar(config_x + 0.5 * bar_width, comp_train_mb, bar_width, label="Compiled (Train)", color="#2563EB", zorder=3)
    axes[1].bar(config_x + 1.5 * bar_width, router_train_mb, bar_width, label="Router (Train)", color="#10B981", zorder=3)
    axes[1].set_title("Peak Allocated VRAM (Compiled vs FLB-Router)")
    axes[1].set_xticks(config_x)
    axes[1].set_xticklabels(configs, rotation=20, ha="right")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    axes[1].set_axisbelow(True)

    fig.suptitle(f"Sequential Speedup and Memory Footprint ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "sequential_speedup_vram.png")


def plot_jepa(metric: str) -> None:
    rows = _load_csv("jepa_training.csv")
    if not rows:
        return

    gpu_name = rows[0].get("gpu", "CUDA GPU")
    configs: List[str] = []
    for row in rows:
        if row["config"] not in configs:
            configs.append(row["config"])

    by_key = {(r["config"], r["mode"]): r for r in rows}
    config_x = np.arange(len(configs))

    # Figure 3: Continuous baseline comparison + chunk-size pipeline scaling
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    bar_width = 0.2
    series = [
        ("Eager Py", "eager", COLORS["eager"]),
        ("Scripted Py", "scripted_py", COLORS["scripted"]),
        ("Compiled Py", "compiled_py", COLORS["compiled"]),
        ("FLB-Router", "router", COLORS["router"]),
    ]

    for idx, (label, prefix, color) in enumerate(series):
        vals, errs = zip(*[_get_timing(by_key[(c, "continuous")], prefix, metric) for c in configs])
        offset = (idx - 1.5) * bar_width
        yerr = errs if metric == "mean" else None
        axes[0].bar(
            config_x + offset,
            vals,
            bar_width,
            yerr=yerr,
            capsize=2.5,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )

    axes[0].set_title("JEPA + MultiscaleDecoder Continuous Training (S=8)")
    axes[0].set_xticks(config_x)
    axes[0].set_xticklabels(configs, rotation=15, ha="right")
    axes[0].set_ylabel(f"Step Time ({metric}, ms)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    modes = [("continuous", "Continuous (S=8)"), ("chunk_2", "Chunk 2 (4x2)"), ("chunk_1", "Chunk 1 (8x1)")]
    mode_width = 0.25
    max_speedup = 1.0
    axes[1].axhline(1.0, color="#1E293B", linestyle="--", linewidth=1.1, zorder=2)

    for idx, (mode_key, mode_label) in enumerate(modes):
        speedups = [
            _get_timing(by_key[(c, mode_key)], "scripted_py", metric)[0]
            / _get_timing(by_key[(c, mode_key)], "router", metric)[0]
            for c in configs
        ]
        max_speedup = max(max_speedup, max(speedups))
        offset = (idx - 1.0) * mode_width
        bars = axes[1].bar(config_x + offset, speedups, mode_width, label=mode_label, color=COLORS[mode_key], zorder=3)
        _annotate_bars(axes[1], bars, speedups, offset=0.022)

    axes[1].set_title("Wavefront Overlap Gain vs Chunk Size (Router vs Scripted)")
    axes[1].set_xticks(config_x)
    axes[1].set_xticklabels(configs, rotation=15, ha="right")
    axes[1].set_ylabel("Speedup vs Scripted Python (x)")
    axes[1].set_ylim(0.75, max(1.55, max_speedup + 0.22))
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].set_axisbelow(True)

    fig.suptitle(f"JEPA + MultiscaleDecoder Training Benchmarks ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "jepa_training_baselines.png")

    # Figure 4: Chunking Speed vs VRAM tradeoff on FLB-Router
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    for idx, (mode_key, mode_label) in enumerate(modes):
        times, errs = zip(*[_get_timing(by_key[(c, mode_key)], "router", metric) for c in configs])
        vrams = [float(by_key[(c, mode_key)]["router_vram_mb"]) for c in configs]
        offset = (idx - 1.0) * mode_width
        yerr = errs if metric == "mean" else None

        axes[0].bar(config_x + offset, times, mode_width, yerr=yerr, capsize=2.5, label=mode_label, color=COLORS[mode_key], zorder=3)
        axes[1].bar(config_x + offset, vrams, mode_width, label=mode_label, color=COLORS[mode_key], zorder=3)

    axes[0].set_title("FLB-Router Step Time by Chunk Size")
    axes[0].set_xticks(config_x)
    axes[0].set_xticklabels(configs, rotation=15, ha="right")
    axes[0].set_ylabel(f"Step Time ({metric}, ms)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    axes[1].set_title("FLB-Router Peak VRAM by Chunk Size")
    axes[1].set_xticks(config_x)
    axes[1].set_xticklabels(configs, rotation=15, ha="right")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_axisbelow(True)

    fig.suptitle(f"Chunked Training Memory vs Latency Tradeoff ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "jepa_chunking_tradeoff.png")


def plot_convergence(metric: str) -> None:
    rows = _load_csv("convergence.csv")
    if not rows:
        return

    gpu_name = rows[0].get("gpu", "CUDA GPU")
    configs: List[str] = []
    for row in rows:
        if row["config"] not in configs:
            configs.append(row["config"])

    # Figure 5: 2x3 line chart (Inference top row, Training bottom row)
    fig, axes = plt.subplots(2, len(configs), figsize=(15, 8.2), sharex=True)
    if len(configs) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    line_specs = [
        ("Eager Sync", "eager_sync", COLORS["eager"], ":", "o"),
        ("Scripted Sync", "scripted_sync", COLORS["scripted"], "-.", "s"),
        ("Compiled Sync", "compiled_sync", COLORS["compiled"], "-", "^"),
        ("Router Fixed (12 iters)", "router_fixed", COLORS["router_fixed"], "--", None),
        ("Router Async (Rollback)", "router_async", COLORS["router"], "-", "D"),
    ]

    for row_idx, mode in enumerate(["inference", "training"]):
        for col_idx, cfg_name in enumerate(configs):
            ax = axes[row_idx, col_idx]
            sub_rows = [r for r in rows if r["config"] == cfg_name and r["mode"] == mode]
            sub_rows.sort(key=lambda r: int(r["actual_iters"]))
            iter_vals = [int(r["actual_iters"]) for r in sub_rows]

            for label, prefix, color, linestyle, marker in line_specs:
                vals, errs = zip(*[_get_timing(r, prefix, metric) for r in sub_rows])
                line_width = 2.4 if prefix == "router_async" else 1.7
                if metric == "mean" and prefix == "router_async":
                    ax.errorbar(
                        iter_vals,
                        vals,
                        yerr=errs,
                        label=label,
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        linewidth=line_width,
                        capsize=3,
                        markersize=5.5,
                    )
                else:
                    ax.plot(
                        iter_vals,
                        vals,
                        label=label,
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        linewidth=line_width,
                        markersize=5,
                    )

            if row_idx == 0:
                ax.set_title(f"{cfg_name} ({sub_rows[0]['layers']}L)")
            if col_idx == 0:
                ax.set_ylabel(f"{mode.capitalize()} ({metric}, ms)")
            if row_idx == 1:
                ax.set_xlabel("Settling Iterations Run (out of 12)")
            ax.set_xticks(iter_vals)
            ax.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        f"Adaptive Convergence and Async Rollback Scaling ({gpu_name})",
        fontsize=13.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    _save_fig(fig, "convergence_latency.png")

    # Figure 6: Inference speedup vs Compiled Sync + VRAM comparison (Fixed vs Async)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    regimes = ["early_3", "mid_6", "late_10", "full_12"]
    regime_labels = ["3/12 iters", "6/12 iters", "10/12 iters", "12/12 iters"]
    regime_x = np.arange(len(regimes))
    regime_width = 0.25
    depth_colors = ["#94A3B8", "#0EA5E9", "#10B981"]

    max_speedup = 1.0
    axes[0].axhline(1.0, color="#1E293B", linestyle="--", linewidth=1.1, zorder=2)

    for idx, cfg_name in enumerate(configs):
        sub_map = {r["regime"]: r for r in rows if r["config"] == cfg_name and r["mode"] == "inference"}
        speedups = [
            _get_timing(sub_map[reg], "compiled_sync", metric)[0]
            / _get_timing(sub_map[reg], "router_async", metric)[0]
            for reg in regimes
        ]
        max_speedup = max(max_speedup, max(speedups))
        offset = (idx - 1.0) * regime_width
        bars = axes[0].bar(
            regime_x + offset,
            speedups,
            regime_width,
            label=cfg_name,
            color=depth_colors[idx % len(depth_colors)],
            zorder=3,
        )
        _annotate_bars(axes[0], bars, speedups, offset=0.025)

    axes[0].set_ylim(0.0, max(1.55, max_speedup * 1.18))
    axes[0].set_title("Inference Speedup: Router Async vs Compiled Sync")
    axes[0].set_xticks(regime_x)
    axes[0].set_xticklabels(regime_labels)
    axes[0].set_ylabel("Speedup vs Compiled Sync (x)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_axisbelow(True)

    config_x = np.arange(len(configs))
    vram_width = 0.2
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
    train_async_early = [
        float([r for r in rows if r["config"] == c and r["mode"] == "training" and r["regime"] == "early_3"][0]["router_async_vram_mb"])
        for c in configs
    ]

    axes[1].bar(config_x - 1.5 * vram_width, inf_fixed, vram_width, label="Inf Fixed (12/12)", color="#CBD5E1", zorder=3)
    axes[1].bar(config_x - 0.5 * vram_width, inf_async, vram_width, label="Inf Async (Peak)", color="#6EE7B7", zorder=3)
    axes[1].bar(config_x + 0.5 * vram_width, train_fixed, vram_width, label="Train Fixed (12/12)", color="#475569", zorder=3)
    axes[1].bar(config_x + 1.5 * vram_width, train_async_early, vram_width, label="Train Async (Early 3/12)", color="#10B981", zorder=3)
    axes[1].set_title("Convergence Peak VRAM: Fixed vs Async Rollback")
    axes[1].set_xticks(config_x)
    axes[1].set_xticklabels(configs)
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_axisbelow(True)

    fig.suptitle(f"Convergence Speedup and Speculative Memory Footprint ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "convergence_speedup_vram.png")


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