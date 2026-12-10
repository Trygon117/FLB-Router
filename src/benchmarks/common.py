import csv
import gc
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent
SRC_DIR = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"
PLOTS_DIR = BENCH_DIR / "plots"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass
class TimingStats:
    mean_ms: float
    median_ms: float
    std_ms: float
    peak_vram_mb: float


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def warmup_gpu(device: torch.device, iters: int = 25) -> None:
    """Bring the GPU out of idle clocks before the first benchmark config."""
    with torch.no_grad():
        a = torch.randn(1024, 1024, device=device)
        b = torch.randn(1024, 1024, device=device)
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize(device)
    del a, b
    clear_cuda()


def default_loss_fn(outputs: Tuple[Any, ...]) -> torch.Tensor:
    return outputs[0].pow(2).mean()


def _summarize_times(times: List[float], peak_vram_mb: float) -> TimingStats:
    return TimingStats(
        mean_ms=statistics.mean(times),
        median_ms=statistics.median(times),
        std_ms=statistics.stdev(times) if len(times) > 1 else 0.0,
        peak_vram_mb=peak_vram_mb,
    )


def time_inference_cuda(
    run_fn: Callable[[torch.Tensor], Any],
    x: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> TimingStats:
    with torch.no_grad():
        for _ in range(warmup):
            run_fn(x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        times: List[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            run_fn(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return _summarize_times(times, peak_vram_mb)


def time_training_cuda(
    run_fn: Callable[[torch.Tensor], Tuple[Any, ...]],
    params: Sequence[torch.nn.Parameter],
    x: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
    loss_fn: Callable[[Tuple[Any, ...]], torch.Tensor] = default_loss_fn,
) -> TimingStats:
    for _ in range(warmup):
        for p in params:
            p.grad = None
        if x.requires_grad:
            x.grad = None
        outputs = run_fn(x)
        loss_fn(outputs).backward()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    times: List[float] = []
    for _ in range(iters):
        for p in params:
            p.grad = None
        if x.requires_grad:
            x.grad = None

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        outputs = run_fn(x)
        loss = loss_fn(outputs)
        loss.backward()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return _summarize_times(times, peak_vram_mb)


def time_custom_step_cuda(
    step_fn: Callable[[], None],
    device: torch.device,
    warmup: int,
    iters: int,
    pre_step_fn: Optional[Callable[[], None]] = None,
) -> TimingStats:
    """Times an arbitrary GPU step with optional untimed setup (e.g. zeroing grads)."""
    for _ in range(warmup):
        if pre_step_fn is not None:
            pre_step_fn()
        step_fn()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    times: List[float] = []
    for _ in range(iters):
        if pre_step_fn is not None:
            pre_step_fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step_fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return _summarize_times(times, peak_vram_mb)


def save_csv(rows: List[Dict[str, Any]], filename: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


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


class JEPAPredictor(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.psi_x = nn.Linear(2 * embed_dim, embed_dim)
        self.psi_h = nn.Linear(2 * embed_dim, embed_dim)
        self.psi_g = nn.Linear(2 * embed_dim, embed_dim)

    def cosine_distance(self, target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(target, pred, dim=-1).mean()

    def forward(
        self,
        forward_in: torch.Tensor,
        lateral_prev: torch.Tensor,
        backward_above: torch.Tensor,
        forward_new: torch.Tensor,
        lateral_new: torch.Tensor,
        backward_new: torch.Tensor,
    ) -> torch.Tensor:
        x_target = forward_in.detach()
        h_target = lateral_prev.detach()
        g_target = backward_above.detach()

        pred_x = self.psi_x(torch.cat([lateral_new, backward_new], dim=-1))
        pred_h = self.psi_h(torch.cat([forward_new, backward_new], dim=-1))
        pred_g = self.psi_g(torch.cat([forward_new, lateral_new], dim=-1))

        loss_f = self.cosine_distance(x_target, pred_x)
        loss_l = self.cosine_distance(h_target, pred_h)
        loss_b = self.cosine_distance(g_target, pred_g)

        return (loss_f + loss_l + loss_b) / 3.0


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
        idx: int,
        tick: int,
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