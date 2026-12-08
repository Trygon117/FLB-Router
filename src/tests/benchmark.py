import copy
import csv
import gc
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flb_router import FlbRouter
from tests.reference import python_wavefront_forward


class TriadicAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)

        self.U_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.R_q = nn.Linear(embed_dim, embed_dim, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_in: torch.Tensor,
        backward_in: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = forward_in.size(0)
        num_tokens = forward_in.size(1)
        embed_dim = forward_in.size(2)

        q_f = self.W_q(forward_in)
        k_f = self.W_k(forward_in)
        v_f = self.W_v(forward_in)

        q_l = self.U_q(lateral_in)
        q_b = self.R_q(backward_in)

        q_gated = q_f * (1.0 + torch.tanh(q_l * q_b))

        q = q_gated.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = k_f.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v_f.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_probs = self.attn_drop(attn_scores.softmax(dim=-1))

        context = (attn_probs @ v).transpose(1, 2).contiguous().view(batch_size, num_tokens, embed_dim)
        return self.proj_drop(self.out_proj(context))


class BenchmarkFLBBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = TriadicAttention(embed_dim, num_heads, dropout=dropout)

        self.norm_mlp = nn.LayerNorm(embed_dim, elementwise_affine=True)
        self.mlp_in = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mlp_out_f = nn.Linear(embed_dim, embed_dim)
        self.mlp_out_h = nn.Linear(embed_dim, embed_dim)
        self.mlp_out_g = nn.Linear(embed_dim, embed_dim)
        self.mlp_drop_f = nn.Dropout(dropout)
        self.mlp_drop_h = nn.Dropout(dropout)
        self.mlp_drop_g = nn.Dropout(dropout)

        self.norm_cand_f = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_cand_h = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_cand_g = nn.LayerNorm(embed_dim, elementwise_affine=False)

        self.norm_out_f = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_out_h = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_out_g = nn.LayerNorm(embed_dim, elementwise_affine=False)

        self.gate_f = nn.Linear(embed_dim * 2, embed_dim)
        self.gate_z = nn.Linear(embed_dim * 2, embed_dim)
        self.gate_s = nn.Linear(embed_dim * 2, embed_dim)

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_prev: torch.Tensor,
        backward_above: torch.Tensor,
        idx: torch.Tensor,
        tick: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out = forward_in + self.attn(forward_in, lateral_prev, backward_above)

        hidden_f, hidden_h, hidden_g = self.mlp_in(self.norm_mlp(attn_out)).chunk(3, dim=-1)

        cand_forward = self.norm_cand_f(self.mlp_drop_f(self.mlp_out_f(hidden_f)))
        cand_lateral = self.norm_cand_h(self.mlp_drop_h(self.mlp_out_h(hidden_h)))
        cand_backward = self.norm_cand_g(self.mlp_drop_g(self.mlp_out_g(hidden_g)))

        f_gate = torch.sigmoid(self.gate_f(torch.cat([cand_forward, forward_in], dim=-1)))
        forward_new = self.norm_out_f(f_gate * forward_in + (1.0 - f_gate) * cand_forward)

        z_gate = torch.sigmoid(self.gate_z(torch.cat([cand_lateral, lateral_prev], dim=-1)))
        lateral_new = self.norm_out_h(z_gate * lateral_prev + (1.0 - z_gate) * cand_lateral)

        s_gate = torch.sigmoid(self.gate_s(torch.cat([cand_backward, backward_above], dim=-1)))
        backward_new = self.norm_out_g(s_gate * backward_above + (1.0 - s_gate) * cand_backward)

        return forward_new, lateral_new, backward_new


@dataclass
class BenchConfig:
    name: str
    layers: int
    batch: int
    steps: int
    patches: int
    embed_dim: int
    heads: int
    warmup: int = 5
    iters: int = 15


def _clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def time_inference_cuda(
    run_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]],
    x: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            run_fn(x)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

        for k in range(iters):
            starts[k].record()
            run_fn(x)
            ends[k].record()

        torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return sum(times) / len(times)


def time_training_cuda(
    run_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]],
    params: List[torch.nn.Parameter],
    x: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        for p in params:
            p.grad = None
        x.grad = None
        out, _ = run_fn(x)
        out.pow(2).mean().backward()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for k in range(iters):
        for p in params:
            p.grad = None
        x.grad = None

        starts[k].record()
        out, _ = run_fn(x)
        loss = out.pow(2).mean()
        loss.backward()
        ends[k].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return sum(times) / len(times)


def _bench_one(
    label: str,
    build_fn: Callable[[], Tuple[nn.Module, Callable[[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]]],
    x_cpu: torch.Tensor,
    cfg: BenchConfig,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Build one baseline on GPU, time inference and training, then free all VRAM."""
    model, run_fn = build_fn()
    x_gpu = x_cpu.to(device)

    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    inf_ms = time_inference_cuda(run_fn, x_gpu, cfg.warmup, cfg.iters)
    inf_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    if label == "router":
        assert not model._compiler._used_trace, f"{cfg.name} fell back to trace instead of script"

    model.train()
    x_train = x_gpu.detach().clone().requires_grad_(True)
    params = list(model.parameters())
    torch.cuda.reset_peak_memory_stats(device)
    trn_ms = time_training_cuda(run_fn, params, x_train, cfg.warmup, cfg.iters)
    trn_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    del model, run_fn, params, x_gpu, x_train
    if label == "compiled":
        torch._dynamo.reset()
    _clear_cuda()
    return inf_ms, inf_mb, trn_ms, trn_mb


def run_config(cfg: BenchConfig, device: torch.device) -> List[dict]:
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
            warnings.simplefilter("ignore")
            layers = nn.ModuleList([torch.jit.script(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(layers, inp, seq_dim=1, keepdim=False)

    def make_compiled():
        layers = nn.ModuleList([torch.compile(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp: python_wavefront_forward(layers, inp, seq_dim=1, keepdim=False)

    def make_router():
        router = FlbRouter(copy.deepcopy(base_layers), seq_dim=1, keepdim=False, debug=False).to(device)
        return router, lambda inp: router(inp)

    eager_inf, _, eager_trn, _ = _bench_one("eager", make_eager, x_cpu, cfg, device)
    scripted_inf, _, scripted_trn, _ = _bench_one("scripted", make_scripted, x_cpu, cfg, device)
    compiled_inf, comp_inf_mb, compiled_trn, comp_trn_mb = _bench_one("compiled", make_compiled, x_cpu, cfg, device)
    router_inf, rtr_inf_mb, router_trn, rtr_trn_mb = _bench_one("router", make_router, x_cpu, cfg, device)

    return [
        {
            "config": cfg.name,
            "mode": "inference",
            "layers": cfg.layers,
            "batch": cfg.batch,
            "steps": cfg.steps,
            "patches": cfg.patches,
            "embed_dim": cfg.embed_dim,
            "heads": cfg.heads,
            "eager_ms": round(eager_inf, 3),
            "scripted_py_ms": round(scripted_inf, 3),
            "compiled_py_ms": round(compiled_inf, 3),
            "router_ms": round(router_inf, 3),
            "speedup_vs_eager": round(eager_inf / router_inf, 2),
            "speedup_vs_scripted": round(scripted_inf / router_inf, 2),
            "speedup_vs_compiled": round(compiled_inf / router_inf, 2),
            "compiled_vram_mb": round(comp_inf_mb, 1),
            "router_vram_mb": round(rtr_inf_mb, 1),
        },
        {
            "config": cfg.name,
            "mode": "training",
            "layers": cfg.layers,
            "batch": cfg.batch,
            "steps": cfg.steps,
            "patches": cfg.patches,
            "embed_dim": cfg.embed_dim,
            "heads": cfg.heads,
            "eager_ms": round(eager_trn, 3),
            "scripted_py_ms": round(scripted_trn, 3),
            "compiled_py_ms": round(compiled_trn, 3),
            "router_ms": round(router_trn, 3),
            "speedup_vs_eager": round(eager_trn / router_trn, 2),
            "speedup_vs_scripted": round(scripted_trn / router_trn, 2),
            "speedup_vs_compiled": round(compiled_trn / router_trn, 2),
            "compiled_vram_mb": round(comp_trn_mb, 1),
            "router_vram_mb": round(rtr_trn_mb, 1),
        },
    ]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for benchmark.py")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmarking FLBBlock on {gpu_name}\n")

    configs = [
        BenchConfig("small_4L", layers=4, batch=2, steps=8, patches=16, embed_dim=64, heads=4),
        BenchConfig("small_8L", layers=8, batch=2, steps=8, patches=16, embed_dim=128, heads=4),
        BenchConfig("medium_8L", layers=8, batch=4, steps=8, patches=32, embed_dim=192, heads=6),
        BenchConfig("deep_12L", layers=12, batch=2, steps=10, patches=32, embed_dim=192, heads=6),
        BenchConfig("heavy_8L", layers=8, batch=8, steps=8, patches=64, embed_dim=256, heads=8),
        BenchConfig("xlarge_8L", layers=8, batch=16, steps=4, patches=128, embed_dim=512, heads=8, warmup=3, iters=10),
    ]

    all_rows: List[dict] = []
    header = (
        f"{'Config':<10} {'Mode':<9} {'L':>2} {'B':>2} {'S':>2} {'P':>3} {'D':>4} "
        f"{'Eager(ms)':>9} {'Script(ms)':>10} {'Comp(ms)':>9} {'Rtr(ms)':>9} "
        f"{'vsEag':>6} {'vsScr':>6} {'vsCmp':>6} {'CmpMB':>7} {'RtrMB':>7}"
    )
    print(header)
    print("-" * len(header))

    for cfg in configs:
        rows = run_config(cfg, device)
        all_rows.extend(rows)
        for r in rows:
            print(
                f"{r['config']:<10} {r['mode']:<9} {r['layers']:>2} {r['batch']:>2} "
                f"{r['steps']:>2} {r['patches']:>3} {r['embed_dim']:>4} "
                f"{r['eager_ms']:>9.2f} {r['scripted_py_ms']:>10.2f} {r['compiled_py_ms']:>9.2f} "
                f"{r['router_ms']:>9.2f} {r['speedup_vs_eager']:>5.2f}x "
                f"{r['speedup_vs_scripted']:>5.2f}x {r['speedup_vs_compiled']:>5.2f}x "
                f"{r['compiled_vram_mb']:>7.1f} {r['router_vram_mb']:>7.1f}"
            )

    out_path = Path(__file__).resolve().parent / "results" / "benchmark.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved CSV results to {out_path}")


if __name__ == "__main__":
    main()