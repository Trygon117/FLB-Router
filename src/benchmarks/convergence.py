import copy
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn

BENCH_DIR = Path(__file__).resolve().parent
SRC_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (
    BenchmarkFLBBlock,
    TimingStats,
    clear_cuda,
    save_csv,
    time_inference_cuda,
    time_training_cuda,
    warmup_gpu,
)
from flb_router import FlbRouter
from tests.reference import python_wavefront_forward


def _configure_dynamo_limits(limit: int = 256) -> None:
    cfg = torch._dynamo.config
    for attr in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, limit)


class ConvergingBenchFLBBlock(nn.Module):
    """Wraps BenchmarkFLBBlock with damped lateral updates and a GPU relative-delta check."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        decay_rate: float = 0.75,
        tol: float = 0.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block = BenchmarkFLBBlock(embed_dim, num_heads, dropout=dropout)
        self.decay_rate = float(decay_rate)
        self.register_buffer("tol", torch.tensor(float(tol), dtype=torch.float32))

    def compute_rel_delta(
        self,
        current_state: torch.Tensor,
        prev_state: torch.Tensor,
    ) -> torch.Tensor:
        diff = (current_state - prev_state).detach()
        prev = prev_state.detach()
        diff_norm = (diff * diff).sum(dim=[1, 2]).sqrt()
        prev_norm = (prev * prev).sum(dim=[1, 2]).sqrt() + 1e-6
        return (diff_norm / prev_norm).max()

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_prev: torch.Tensor,
        backward_above: torch.Tensor,
        idx: int,
        tick: int,
        decay_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cand_f, cand_l, cand_b = self.block(forward_in, lateral_prev, backward_above, idx, tick)

        d = decay_list[idx]
        lateral_new = lateral_prev + d * (cand_l - lateral_prev)

        rel_delta = self.compute_rel_delta(lateral_new, lateral_prev)
        converged = rel_delta < self.tol
        new_decay = d * self.decay_rate

        return cand_f, lateral_new, cand_b, converged, new_decay


@dataclass
class ConvConfig:
    name: str
    layers: int
    batch: int
    patches: int
    embed_dim: int
    heads: int
    max_iters: int = 12
    warmup: int = 4
    iters: int = 15


def _set_tol(model: nn.Module, tol: float) -> None:
    for mod in model.modules():
        if hasattr(mod, "tol") and isinstance(mod.tol, torch.Tensor):
            mod.tol.fill_(tol)
    compiler = getattr(model, "_compiler", None)
    if compiler is not None and compiler._compiled is not None:
        for compiled_mod in compiler._compiled:
            if hasattr(compiled_mod, "tol"):
                compiled_mod.tol.fill_(tol)


def _calibrate_thresholds(
    base_layers: nn.ModuleList,
    x_cpu: torch.Tensor,
    max_iters: int,
    regimes: List[Tuple[str, int]],
    device: torch.device,
) -> List[Tuple[str, int, float]]:
    """Run one untimed settling trace to pick tol values for exact target stopping passes."""
    layers = copy.deepcopy(base_layers).to(device)
    layers.eval()
    token_x = x_cpu.to(device).select(1, 0)
    num_layers = len(layers)

    l_state: List[torch.Tensor] = []
    b_state: List[torch.Tensor] = []
    d_state = [
        torch.full((), 1.0, dtype=token_x.dtype, device=device) for _ in range(num_layers)
    ]
    zero_d = torch.zeros((), dtype=token_x.dtype, device=device)
    pass_max_deltas: List[float] = []

    with torch.no_grad():
        for k in range(max_iters):
            f_cur: List[torch.Tensor] = []
            l_next: List[torch.Tensor] = []
            b_next: List[torch.Tensor] = []
            d_next: List[torch.Tensor] = []
            deltas: List[float] = []

            for i in range(num_layers):
                f_in = token_x if i == 0 else f_cur[i - 1]
                l_in = torch.zeros_like(f_in) if k == 0 else l_state[i]
                b_in = (
                    torch.zeros_like(f_in)
                    if (i == num_layers - 1 or k == 0)
                    else b_state[i + 1]
                )
                d_list = [
                    d_next[j] if j < i else (d_state[i] if j == i else zero_d)
                    for j in range(num_layers)
                ]
                f_out, l_out, b_out, _, d_out = layers[i](
                    f_in, l_in, b_in, i, i + 2 * k, d_list
                )
                deltas.append(float(layers[i].compute_rel_delta(l_out, l_in).item()))
                f_cur.append(f_out)
                l_next.append(l_out)
                b_next.append(b_out)
                d_next.append(d_out)

            pass_max_deltas.append(max(deltas))
            l_state, b_state, d_state = l_next, b_next, d_next

    del layers, token_x, l_state, b_state, d_state, zero_d
    clear_cuda()

    calibrated: List[Tuple[str, int, float]] = []
    for name, target_iters in regimes:
        if target_iters >= max_iters:
            calibrated.append((name, target_iters, 0.0))
            continue

        k_star = target_iters - 1
        prev_min = min(pass_max_deltas[:k_star])
        cur_val = pass_max_deltas[k_star]
        if cur_val < prev_min:
            tol = 0.5 * (cur_val + prev_min)
        else:
            tol = cur_val * 1.01
        calibrated.append((name, target_iters, tol))

    return calibrated


def _bench_regimes(
    label: str,
    build_fn: Callable[[], Tuple[nn.Module, Callable[[torch.Tensor], Tuple[Any, ...]]]],
    x_cpu: torch.Tensor,
    cfg: ConvConfig,
    calibrated: List[Tuple[str, int, float]],
    device: torch.device,
) -> Tuple[Dict[str, TimingStats], Dict[str, TimingStats], Dict[str, int]]:
    model, run_fn = build_fn()
    x_gpu = x_cpu.to(device)
    x_train = x_gpu.detach().clone().requires_grad_(True)
    params = list(model.parameters())

    inf_results: Dict[str, TimingStats] = {}
    trn_results: Dict[str, TimingStats] = {}
    actual_iters: Dict[str, int] = {}

    if label == "router_fixed":
        model.eval()
        inf_fixed = time_inference_cuda(run_fn, x_gpu, device, cfg.warmup, cfg.iters)
        model.train()
        trn_fixed = time_training_cuda(run_fn, params, x_train, device, cfg.warmup, cfg.iters)
        for name, _, _ in calibrated:
            inf_results[name] = inf_fixed
            trn_results[name] = trn_fixed
            actual_iters[name] = cfg.max_iters
    else:
        for name, _, tol in calibrated:
            _set_tol(model, tol)

            model.eval()
            inf_results[name] = time_inference_cuda(run_fn, x_gpu, device, cfg.warmup, cfg.iters)
            if label == "router_async":
                actual_iters[name] = model.last_iters()[0]

            model.train()
            trn_results[name] = time_training_cuda(
                run_fn, params, x_train, device, cfg.warmup, cfg.iters
            )
            clear_cuda()

    del model, run_fn, params, x_gpu, x_train
    if label == "compiled":
        torch._dynamo.reset()
    clear_cuda()
    return inf_results, trn_results, actual_iters


def _run_config(cfg: ConvConfig, device: torch.device, gpu_name: str) -> List[Dict[str, Any]]:
    torch.manual_seed(42)
    base_layers = nn.ModuleList(
        [ConvergingBenchFLBBlock(cfg.embed_dim, cfg.heads) for _ in range(cfg.layers)]
    )
    x_cpu = torch.randn(cfg.batch, 1, cfg.patches, cfg.embed_dim)
    layer_vars = {"decay": 1.0}

    regimes = [
        ("early_3", 3),
        ("mid_6", 6),
        ("late_10", 10),
        ("full_12", cfg.max_iters),
    ]
    calibrated = _calibrate_thresholds(base_layers, x_cpu, cfg.max_iters, regimes, device)

    def make_eager():
        layers = copy.deepcopy(base_layers).to(device)
        return layers, lambda inp: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            max_iters=cfg.max_iters,
            converge_fraction=1.0,
        )

    def make_scripted():
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*torch\.jit\.script.*deprecated.*",
                category=FutureWarning,
            )
            layers = nn.ModuleList([torch.jit.script(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            max_iters=cfg.max_iters,
            converge_fraction=1.0,
        )

    def make_compiled():
        torch._dynamo.reset()
        _configure_dynamo_limits(256)
        layers = nn.ModuleList([torch.compile(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            max_iters=cfg.max_iters,
            converge_fraction=1.0,
        )

    def make_router_fixed():
        router = FlbRouter(
            copy.deepcopy(base_layers),
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            debug=False,
        ).to(device)
        return router, lambda inp: router(inp, max_iters=cfg.max_iters, converge_fraction=None)

    def make_router_async():
        router = FlbRouter(
            copy.deepcopy(base_layers),
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            debug=False,
        ).to(device)
        return router, lambda inp: router(inp, max_iters=cfg.max_iters, converge_fraction=1.0)

    eag_inf, eag_trn, _ = _bench_regimes("eager", make_eager, x_cpu, cfg, calibrated, device)
    scr_inf, scr_trn, _ = _bench_regimes("scripted", make_scripted, x_cpu, cfg, calibrated, device)
    cmp_inf, cmp_trn, _ = _bench_regimes("compiled", make_compiled, x_cpu, cfg, calibrated, device)
    fix_inf, fix_trn, _ = _bench_regimes("router_fixed", make_router_fixed, x_cpu, cfg, calibrated, device)
    asy_inf, asy_trn, act_iters = _bench_regimes("router_async", make_router_async, x_cpu, cfg, calibrated, device)

    rows: List[Dict[str, Any]] = []
    for mode, eag_d, scr_d, cmp_d, fix_d, asy_d in [
        ("inference", eag_inf, scr_inf, cmp_inf, fix_inf, asy_inf),
        ("training", eag_trn, scr_trn, cmp_trn, fix_trn, asy_trn),
    ]:
        for name, target_iters, tol in calibrated:
            eag = eag_d[name]
            scr = scr_d[name]
            cmp = cmp_d[name]
            fix = fix_d[name]
            asy = asy_d[name]
            rows.append(
                {
                    "gpu": gpu_name,
                    "config": cfg.name,
                    "mode": mode,
                    "regime": name,
                    "layers": cfg.layers,
                    "batch": cfg.batch,
                    "patches": cfg.patches,
                    "embed_dim": cfg.embed_dim,
                    "heads": cfg.heads,
                    "max_iters": cfg.max_iters,
                    "target_iters": target_iters,
                    "actual_iters": act_iters[name],
                    "tol": round(tol, 5),
                    "iters": cfg.iters,
                    "eager_sync_ms": round(eag.mean_ms, 3),
                    "eager_sync_median_ms": round(eag.median_ms, 3),
                    "eager_sync_std_ms": round(eag.std_ms, 3),
                    "scripted_sync_ms": round(scr.mean_ms, 3),
                    "scripted_sync_median_ms": round(scr.median_ms, 3),
                    "scripted_sync_std_ms": round(scr.std_ms, 3),
                    "compiled_sync_ms": round(cmp.mean_ms, 3),
                    "compiled_sync_median_ms": round(cmp.median_ms, 3),
                    "compiled_sync_std_ms": round(cmp.std_ms, 3),
                    "router_fixed_ms": round(fix.mean_ms, 3),
                    "router_fixed_median_ms": round(fix.median_ms, 3),
                    "router_fixed_std_ms": round(fix.std_ms, 3),
                    "router_async_ms": round(asy.mean_ms, 3),
                    "router_async_median_ms": round(asy.median_ms, 3),
                    "router_async_std_ms": round(asy.std_ms, 3),
                    "speedup_vs_fixed": round(fix.mean_ms / asy.mean_ms, 2),
                    "speedup_vs_eager": round(eag.mean_ms / asy.mean_ms, 2),
                    "speedup_vs_scripted": round(scr.mean_ms / asy.mean_ms, 2),
                    "speedup_vs_compiled": round(cmp.mean_ms / asy.mean_ms, 2),
                    "compiled_vram_mb": round(cmp.peak_vram_mb, 1),
                    "router_fixed_vram_mb": round(fix.peak_vram_mb, 1),
                    "router_async_vram_mb": round(asy.peak_vram_mb, 1),
                }
            )
    return rows


def run_convergence_benchmark() -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for convergence.py")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    warmup_gpu(device)
    print(f"\n=== Convergence & Async Rollback Benchmark ({gpu_name}) ===\n")

    configs = [
        ConvConfig("conv_4L", layers=4, batch=2, patches=16, embed_dim=64, heads=4),
        ConvConfig("conv_8L", layers=8, batch=4, patches=32, embed_dim=192, heads=6),
        ConvConfig("conv_12L", layers=12, batch=2, patches=32, embed_dim=192, heads=6, warmup=3, iters=12),
    ]

    header = (
        f"{'Config':<9} {'Mode':<9} {'Regime':<8} {'Hit':>5} "
        f"{'EagSyn(ms)':>11} {'ScrSyn(ms)':>11} {'CmpSyn(ms)':>11} "
        f"{'RtrFix(ms)':>11} {'RtrAsy(ms)':>11} "
        f"{'vsFix':>6} {'vsScr':>6} {'vsCmp':>6} {'FixMB':>6} {'AsyMB':>6}"
    )
    print(header)
    print("-" * len(header))

    all_rows: List[Dict[str, Any]] = []
    for cfg in configs:
        rows = _run_config(cfg, device, gpu_name)
        all_rows.extend(rows)
        for r in rows:
            hit_s = f"{r['actual_iters']}/{r['max_iters']}"
            print(
                f"{r['config']:<9} {r['mode']:<9} {r['regime']:<8} {hit_s:>5} "
                f"{r['eager_sync_ms']:>11.2f} {r['scripted_sync_ms']:>11.2f} "
                f"{r['compiled_sync_ms']:>11.2f} {r['router_fixed_ms']:>11.2f} "
                f"{r['router_async_ms']:>11.2f} "
                f"{r['speedup_vs_fixed']:>5.2f}x {r['speedup_vs_scripted']:>5.2f}x "
                f"{r['speedup_vs_compiled']:>5.2f}x "
                f"{r['router_fixed_vram_mb']:>6.1f} {r['router_async_vram_mb']:>6.1f}"
            )

    out_path = save_csv(all_rows, "convergence.csv")
    print(f"\nSaved CSV results to {out_path}")
    return all_rows


if __name__ == "__main__":
    run_convergence_benchmark()