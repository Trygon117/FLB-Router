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


@dataclass
class SeqConfig:
    name: str
    layers: int
    batch: int
    steps: int
    patches: int
    embed_dim: int
    heads: int
    warmup: int = 5
    iters: int = 20


def _bench_one(
    label: str,
    build_fn: Callable[[], Tuple[nn.Module, Callable[[torch.Tensor], Tuple[Any, ...]]]],
    x_cpu: torch.Tensor,
    cfg: SeqConfig,
    device: torch.device,
) -> Tuple[TimingStats, TimingStats]:
    model, run_fn = build_fn()
    x_gpu = x_cpu.to(device)

    model.eval()
    inf_stats = time_inference_cuda(run_fn, x_gpu, device, cfg.warmup, cfg.iters)

    model.train()
    x_train = x_gpu.detach().clone().requires_grad_(True)
    params = list(model.parameters())
    trn_stats = time_training_cuda(run_fn, params, x_train, device, cfg.warmup, cfg.iters)

    del model, run_fn, params, x_gpu, x_train
    if label == "compiled":
        torch._dynamo.reset()
    clear_cuda()
    return inf_stats, trn_stats


def _run_config(cfg: SeqConfig, device: torch.device, gpu_name: str) -> List[Dict[str, Any]]:
    torch.manual_seed(42)
    base_layers = nn.ModuleList(
        [BenchmarkFLBBlock(cfg.embed_dim, cfg.heads) for _ in range(cfg.layers)]
    )
    x_cpu = torch.randn(cfg.batch, cfg.steps, cfg.patches, cfg.embed_dim)

    def make_eager():
        layers = copy.deepcopy(base_layers).to(device)
        return layers, lambda inp: python_wavefront_forward(layers, inp, seq_dim=1, keepdim=False)

    def make_scripted():
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*torch\.jit\.script.*deprecated.*",
                category=FutureWarning,
            )
            layers = nn.ModuleList([torch.jit.script(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(layers, inp, seq_dim=1, keepdim=False)

    def make_compiled():
        layers = nn.ModuleList([torch.compile(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(layers, inp, seq_dim=1, keepdim=False)

    def make_router():
        router = FlbRouter(copy.deepcopy(base_layers), seq_dim=1, keepdim=False, debug=False).to(device)
        return router, lambda inp: router(inp)

    eager_inf, eager_trn = _bench_one("eager", make_eager, x_cpu, cfg, device)
    script_inf, script_trn = _bench_one("scripted", make_scripted, x_cpu, cfg, device)
    comp_inf, comp_trn = _bench_one("compiled", make_compiled, x_cpu, cfg, device)
    rtr_inf, rtr_trn = _bench_one("router", make_router, x_cpu, cfg, device)

    def _pack_row(
        mode: str,
        eag: TimingStats,
        scr: TimingStats,
        cmp: TimingStats,
        rtr: TimingStats,
    ) -> Dict[str, Any]:
        return {
            "gpu": gpu_name,
            "config": cfg.name,
            "mode": mode,
            "layers": cfg.layers,
            "batch": cfg.batch,
            "steps": cfg.steps,
            "patches": cfg.patches,
            "embed_dim": cfg.embed_dim,
            "heads": cfg.heads,
            "iters": cfg.iters,
            "eager_ms": round(eag.mean_ms, 3),
            "eager_median_ms": round(eag.median_ms, 3),
            "eager_std_ms": round(eag.std_ms, 3),
            "scripted_py_ms": round(scr.mean_ms, 3),
            "scripted_py_median_ms": round(scr.median_ms, 3),
            "scripted_py_std_ms": round(scr.std_ms, 3),
            "compiled_py_ms": round(cmp.mean_ms, 3),
            "compiled_py_median_ms": round(cmp.median_ms, 3),
            "compiled_py_std_ms": round(cmp.std_ms, 3),
            "router_ms": round(rtr.mean_ms, 3),
            "router_median_ms": round(rtr.median_ms, 3),
            "router_std_ms": round(rtr.std_ms, 3),
            "speedup_vs_eager": round(eag.mean_ms / rtr.mean_ms, 2),
            "speedup_vs_scripted": round(scr.mean_ms / rtr.mean_ms, 2),
            "speedup_vs_compiled": round(cmp.mean_ms / rtr.mean_ms, 2),
            "eager_vram_mb": round(eag.peak_vram_mb, 1),
            "scripted_vram_mb": round(scr.peak_vram_mb, 1),
            "compiled_vram_mb": round(cmp.peak_vram_mb, 1),
            "router_vram_mb": round(rtr.peak_vram_mb, 1),
        }

    return [
        _pack_row("inference", eager_inf, script_inf, comp_inf, rtr_inf),
        _pack_row("training", eager_trn, script_trn, comp_trn, rtr_trn),
    ]


def run_sequential_benchmark() -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for sequential.py")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    warmup_gpu(device)
    print(f"\n=== Sequential Wavefront Benchmark ({gpu_name}) ===\n")

    configs = [
        SeqConfig("small_4L", layers=4, batch=2, steps=8, patches=16, embed_dim=64, heads=4),
        SeqConfig("small_8L", layers=8, batch=2, steps=8, patches=16, embed_dim=128, heads=4),
        SeqConfig("medium_8L", layers=8, batch=4, steps=8, patches=32, embed_dim=192, heads=6),
        SeqConfig("deep_12L", layers=12, batch=2, steps=10, patches=32, embed_dim=192, heads=6),
        SeqConfig("heavy_8L", layers=8, batch=8, steps=8, patches=64, embed_dim=256, heads=8),
        SeqConfig("xlarge_8L", layers=8, batch=16, steps=4, patches=128, embed_dim=512, heads=8, warmup=4, iters=15),
    ]

    header = (
        f"{'Config':<10} {'Mode':<9} {'L':>2} {'B':>2} {'S':>2} {'P':>3} {'D':>4} "
        f"{'Eager(ms)':>13} {'Script(ms)':>13} {'Comp(ms)':>13} {'Rtr(ms)':>13} "
        f"{'vsEag':>6} {'vsScr':>6} {'vsCmp':>6} {'CmpMB':>7} {'RtrMB':>7}"
    )
    print(header)
    print("-" * len(header))

    all_rows: List[Dict[str, Any]] = []
    for cfg in configs:
        rows = _run_config(cfg, device, gpu_name)
        all_rows.extend(rows)
        for r in rows:
            eag_s = f"{r['eager_ms']:.2f}+/-{r['eager_std_ms']:.2f}"
            scr_s = f"{r['scripted_py_ms']:.2f}+/-{r['scripted_py_std_ms']:.2f}"
            cmp_s = f"{r['compiled_py_ms']:.2f}+/-{r['compiled_py_std_ms']:.2f}"
            rtr_s = f"{r['router_ms']:.2f}+/-{r['router_std_ms']:.2f}"
            print(
                f"{r['config']:<10} {r['mode']:<9} {r['layers']:>2} {r['batch']:>2} "
                f"{r['steps']:>2} {r['patches']:>3} {r['embed_dim']:>4} "
                f"{eag_s:>13} {scr_s:>13} {cmp_s:>13} {rtr_s:>13} "
                f"{r['speedup_vs_eager']:>5.2f}x {r['speedup_vs_scripted']:>5.2f}x "
                f"{r['speedup_vs_compiled']:>5.2f}x {r['compiled_vram_mb']:>7.1f} "
                f"{r['router_vram_mb']:>7.1f}"
            )

    out_path = save_csv(all_rows, "sequential.csv")
    print(f"\nSaved CSV results to {out_path}")
    return all_rows


if __name__ == "__main__":
    run_sequential_benchmark()