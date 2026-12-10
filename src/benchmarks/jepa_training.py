import copy
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent
SRC_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (
    JEPAPredictor,
    TimingStats,
    TriadicAttention,
    clear_cuda,
    save_csv,
    time_custom_step_cuda,
    warmup_gpu,
)
from flb_router import FlbRouter
from tests.reference import python_wavefront_forward


def _configure_dynamo_limits(limit: int = 256) -> None:
    cfg = torch._dynamo.config
    for attr in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, limit)


class JEPAFLBBlock(nn.Module):
    """Encoder block with detached temporal states, stacked laterals, and JEPA aux loss."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        depth: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.aux_scale = 1.0 / float(depth)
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

        self.jepa = JEPAPredictor(embed_dim)

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_list: List[torch.Tensor],
        backward_above: torch.Tensor,
        idx: int,
        tick: int,
        aux_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Detach recurrent temporal inputs so gradients stay local to each pass.
        lateral_prev = lateral_list[idx].detach()
        bwd_in = backward_above.detach()

        attn_out = forward_in + self.attn(forward_in, lateral_prev, bwd_in)
        hidden_f, hidden_h, hidden_g = self.mlp_in(self.norm_mlp(attn_out)).chunk(3, dim=-1)

        cand_forward = self.norm_cand_f(self.mlp_drop_f(self.mlp_out_f(hidden_f)))
        cand_lateral = self.norm_cand_h(self.mlp_drop_h(self.mlp_out_h(hidden_h)))
        cand_backward = self.norm_cand_g(self.mlp_drop_g(self.mlp_out_g(hidden_g)))

        f_gate = torch.sigmoid(self.gate_f(torch.cat([cand_forward, forward_in], dim=-1)))
        forward_new = self.norm_out_f(f_gate * forward_in + (1.0 - f_gate) * cand_forward)

        z_gate = torch.sigmoid(self.gate_z(torch.cat([cand_lateral, lateral_prev], dim=-1)))
        lateral_new = self.norm_out_h(z_gate * lateral_prev + (1.0 - z_gate) * cand_lateral)

        s_gate = torch.sigmoid(self.gate_s(torch.cat([cand_backward, bwd_in], dim=-1)))
        backward_new = self.norm_out_g(s_gate * bwd_in + (1.0 - s_gate) * cand_backward)

        block_aux = self.jepa(
            forward_in, lateral_prev, bwd_in,
            forward_new, lateral_new, backward_new,
        )
        new_aux = aux_list[idx] + block_aux * self.aux_scale

        return forward_new, lateral_new, backward_new, new_aux


class MultiscaleDecoderBlock(nn.Module):
    """Top heterogeneous decoder layer fusing all encoder laterals and top forward state."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        num_classes: int = 10,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        fused_dim = embed_dim * (depth + 1)

        self.multiscale_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(embed_dim, elementwise_affine=False)

        self.attn_pool = nn.Linear(embed_dim, 1)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_list: List[torch.Tensor],
        backward_above: torch.Tensor,
        idx: int,
        tick: int,
        aux_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        multiscale_tokens = torch.cat(lateral_list[:idx] + [forward_in], dim=-1)
        fused_tokens = self.multiscale_proj(multiscale_tokens)

        normed_tokens = self.norm_attn(fused_tokens)
        attn_out, _ = self.self_attn(normed_tokens, normed_tokens, normed_tokens, need_weights=False)
        decoder_state = self.norm_out(fused_tokens + self.attn_drop(attn_out))

        pool_weights = F.softmax(self.attn_pool(decoder_state), dim=1)
        pooled = (pool_weights * decoder_state).sum(dim=1)
        logits = self.classifier(pooled)

        return logits, decoder_state, decoder_state, aux_list[idx]


@dataclass
class JEPAConfig:
    name: str
    depth: int
    batch: int
    steps: int
    patches: int
    embed_dim: int
    heads: int
    num_classes: int = 10
    warmup: int = 5
    iters: int = 20


RunChunkFn = Callable[
    [torch.Tensor, Optional[Sequence[torch.Tensor]], Optional[Sequence[torch.Tensor]]],
    Tuple[Any, ...],
]


def _make_training_step(
    run_fn: RunChunkFn,
    params: Sequence[torch.nn.Parameter],
    x_train: torch.Tensor,
    labels: torch.Tensor,
    depth: int,
    steps: int,
    chunk_size: int,
) -> Tuple[Callable[[], None], Callable[[], None]]:
    def pre_step() -> None:
        for p in params:
            p.grad = None
        if x_train.requires_grad:
            x_train.grad = None

    def step() -> None:
        init_lats: Optional[List[torch.Tensor]] = None
        init_bwds: Optional[List[torch.Tensor]] = None

        for start in range(0, steps, chunk_size):
            end = min(start + chunk_size, steps)
            is_last = end >= steps
            chunk_x = x_train[:, start:end]

            logits, lats, bwds, aux_per_layer = run_fn(chunk_x, init_lats, init_bwds)
            aux_loss = torch.stack(aux_per_layer[:depth]).sum()

            if is_last:
                ce_loss = F.cross_entropy(logits[:, -1], labels)
                (ce_loss + aux_loss).backward()
            else:
                aux_loss.backward()
                init_lats = [t.detach() for t in lats]
                init_bwds = [t.detach() for t in bwds]

    return pre_step, step


def _bench_baseline_modes(
    label: str,
    build_fn: Callable[[], Tuple[nn.Module, RunChunkFn]],
    x_cpu: torch.Tensor,
    labels_cpu: torch.Tensor,
    cfg: JEPAConfig,
    modes: List[Tuple[str, int]],
    device: torch.device,
) -> Dict[str, TimingStats]:
    model, run_fn = build_fn()
    model.train()
    params = list(model.parameters())
    x_train = x_cpu.to(device).detach().clone().requires_grad_(True)
    labels = labels_cpu.to(device)

    results: Dict[str, TimingStats] = {}
    for mode_name, chunk_size in modes:
        if label == "compiled":
            torch._dynamo.reset()
            _configure_dynamo_limits(256)
        pre_step, step = _make_training_step(
            run_fn, params, x_train, labels, cfg.depth, cfg.steps, chunk_size
        )
        results[mode_name] = time_custom_step_cuda(
            step, device, cfg.warmup, cfg.iters, pre_step_fn=pre_step
        )
        clear_cuda()

    del model, run_fn, params, x_train, labels
    if label == "compiled":
        torch._dynamo.reset()
    clear_cuda()
    return results


def _run_config(cfg: JEPAConfig, device: torch.device, gpu_name: str) -> List[Dict[str, Any]]:
    torch.manual_seed(42)
    base_layers = nn.ModuleList(
        [JEPAFLBBlock(cfg.embed_dim, cfg.heads, cfg.depth) for _ in range(cfg.depth)]
        + [MultiscaleDecoderBlock(cfg.embed_dim, cfg.depth, cfg.heads, cfg.num_classes)]
    )
    x_cpu = torch.randn(cfg.batch, cfg.steps, cfg.patches, cfg.embed_dim)
    labels_cpu = torch.randint(0, cfg.num_classes, (cfg.batch,))

    layer_vars = {"aux": 0}
    modes = [
        ("continuous", cfg.steps),
        ("chunk_2", 2),
        ("chunk_1", 1),
    ]

    def make_eager() -> Tuple[nn.Module, RunChunkFn]:
        layers = copy.deepcopy(base_layers).to(device)
        return layers, lambda inp, lats, bwds: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            init_laterals=lats,
            init_backwards=bwds,
            layer_vars=layer_vars,
            stack_laterals=True,
        )

    def make_scripted() -> Tuple[nn.Module, RunChunkFn]:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*torch\.jit\.script.*deprecated.*",
                category=FutureWarning,
            )
            layers = nn.ModuleList([torch.jit.script(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp, lats, bwds: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            init_laterals=lats,
            init_backwards=bwds,
            layer_vars=layer_vars,
            stack_laterals=True,
        )

    def make_compiled() -> Tuple[nn.Module, RunChunkFn]:
        torch._dynamo.reset()
        _configure_dynamo_limits(256)
        layers = nn.ModuleList([torch.compile(copy.deepcopy(l)) for l in base_layers]).to(device)
        return layers, lambda inp, lats, bwds: python_wavefront_forward(
            layers,
            inp,
            seq_dim=1,
            keepdim=False,
            init_laterals=lats,
            init_backwards=bwds,
            layer_vars=layer_vars,
            stack_laterals=True,
        )

    def make_router() -> Tuple[nn.Module, RunChunkFn]:
        router = FlbRouter(
            copy.deepcopy(base_layers),
            seq_dim=1,
            keepdim=False,
            layer_vars=layer_vars,
            stack_laterals=True,
            debug=False,
        ).to(device)
        return router, lambda inp, lats, bwds: router(
            inp, init_laterals=lats, init_backwards=bwds
        )

    eager_res = _bench_baseline_modes("eager", make_eager, x_cpu, labels_cpu, cfg, modes, device)
    script_res = _bench_baseline_modes("scripted", make_scripted, x_cpu, labels_cpu, cfg, modes, device)
    comp_res = _bench_baseline_modes("compiled", make_compiled, x_cpu, labels_cpu, cfg, modes, device)
    rtr_res = _bench_baseline_modes("router", make_router, x_cpu, labels_cpu, cfg, modes, device)

    rows: List[Dict[str, Any]] = []
    for mode_name, chunk_size in modes:
        eag = eager_res[mode_name]
        scr = script_res[mode_name]
        cmp = comp_res[mode_name]
        rtr = rtr_res[mode_name]
        rows.append(
            {
                "gpu": gpu_name,
                "config": cfg.name,
                "mode": mode_name,
                "chunk_size": chunk_size,
                "encoder_depth": cfg.depth,
                "total_layers": cfg.depth + 1,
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
        )
    return rows


def run_jepa_training_benchmark() -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for jepa_training.py")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    warmup_gpu(device)
    print(f"\n=== JEPA + MultiscaleDecoder Training Benchmark ({gpu_name}) ===\n")

    configs = [
        JEPAConfig("jepa_4L", depth=4, batch=4, steps=8, patches=16, embed_dim=128, heads=4),
        JEPAConfig("jepa_8L_med", depth=8, batch=4, steps=8, patches=32, embed_dim=192, heads=6),
        JEPAConfig("jepa_12L_deep", depth=12, batch=2, steps=8, patches=32, embed_dim=192, heads=6),
        JEPAConfig("jepa_8L_heavy", depth=8, batch=8, steps=8, patches=64, embed_dim=256, heads=8, warmup=4, iters=15),
    ]

    header = (
        f"{'Config':<14} {'Mode':<10} {'L':>2} {'B':>2} {'S':>2} {'P':>3} {'D':>4} "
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
                f"{r['config']:<14} {r['mode']:<10} {r['total_layers']:>2} {r['batch']:>2} "
                f"{r['steps']:>2} {r['patches']:>3} {r['embed_dim']:>4} "
                f"{eag_s:>13} {scr_s:>13} {cmp_s:>13} {rtr_s:>13} "
                f"{r['speedup_vs_eager']:>5.2f}x {r['speedup_vs_scripted']:>5.2f}x "
                f"{r['speedup_vs_compiled']:>5.2f}x {r['compiled_vram_mb']:>7.1f} "
                f"{r['router_vram_mb']:>7.1f}"
            )

    out_path = save_csv(all_rows, "jepa_training.csv")
    print(f"\nSaved CSV results to {out_path}")
    return all_rows


if __name__ == "__main__":
    run_jepa_training_benchmark()