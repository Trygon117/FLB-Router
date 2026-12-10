from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class ParityFLBBlock(nn.Module):
    """Basic TorchScript FLB block combining forward, lateral, and backward signals."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        hidden = torch.tanh(self.fwd_proj(fwd) + self.lat_proj(lat) + self.bwd_proj(bwd))
        return hidden, 0.5 * hidden, 0.25 * hidden


class ScriptedDropoutBlock(nn.Module):
    """FLB block with dropout to verify train and eval mode switching."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(p=0.5)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        hidden = self.drop(torch.tanh(self.proj(fwd + 0.5 * lat + 0.25 * bwd)))
        return hidden, hidden, hidden


class UnscriptableBlock(nn.Module):
    """Uses a Python lambda so torch.jit.script fails cleanly."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        half = lambda tensor: 0.5 * tensor
        hidden = torch.tanh(self.proj(fwd + half(lat) + half(bwd)))
        return hidden, hidden, hidden


class IndexTickFLBBlock(nn.Module):
    """Branches directly on integer layer index and logical tick."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        if idx == 0:
            base = fwd + 0.2 * bwd
        else:
            base = fwd + 0.5 * lat + 0.3 * bwd

        scale = 1.0 + 0.05 * float(tick) if tick % 2 == 0 else 1.0 - 0.05 * float(tick)
        hidden = torch.tanh(self.proj(base)) * scale
        return hidden, hidden, hidden


class ResizingFLBBlock(nn.Module):
    """Produces different channel widths for forward, lateral, and backward outputs."""

    def __init__(self, in_dim: int, fwd_out_dim: int, bwd_out_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, in_dim)
        self.fwd_head = nn.Linear(in_dim, fwd_out_dim)
        self.bwd_head = nn.Linear(in_dim, bwd_out_dim)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        hidden = torch.tanh(self.in_proj(fwd + 0.5 * lat + 0.25 * bwd))
        return self.fwd_head(hidden), hidden, self.bwd_head(hidden)


class CustomVarsFLBBlock(nn.Module):
    """Exercises scalar aux loss accumulation, upward skips, and zeroed downward slots."""

    def __init__(self, dim: int, num_layers: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.num_layers = num_layers

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
        aux: List[torch.Tensor],
        skip: List[torch.Tensor],
    ):
        up_skip = skip[0] if idx > 0 else torch.zeros_like(fwd)
        down_slot = skip[self.num_layers - 1] if idx < self.num_layers - 1 else torch.zeros_like(fwd)

        hidden = torch.tanh(self.proj(fwd + 0.5 * lat + 0.25 * bwd + 0.1 * up_skip + down_slot))
        step_loss = (hidden - fwd).pow(2).mean()
        new_aux = aux[idx] + step_loss
        new_skip = 0.5 * hidden
        return hidden, 0.5 * hidden, 0.25 * hidden, new_aux, new_skip


class DownwardMaskProbeBlock(nn.Module):
    """Accumulates any non-zero values leaked into disallowed upper slots (j > idx)."""

    def __init__(self, dim: int, num_layers: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.num_layers = num_layers

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
        probe: List[torch.Tensor],
        leak_seen: List[torch.Tensor],
    ):
        hidden = torch.tanh(self.proj(fwd + 0.2 * lat + 0.2 * bwd))
        leak = leak_seen[idx]
        for slot in range(idx + 1, self.num_layers):
            leak = leak + probe[slot].abs().sum()
        new_probe = torch.ones_like(fwd) * float(idx + 1)
        return hidden, hidden, hidden, new_probe, leak


class ConvergingFLBBlock(nn.Module):
    """Converges once the per-token iteration reaches settle_iter, with a scalar aux loss."""

    def __init__(self, dim: int, settle_iter: int) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)
        self.settle_iter = settle_iter

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
        aux: List[torch.Tensor],
    ):
        iter_idx = (tick - idx) // 2
        hidden = torch.tanh(self.fwd_proj(fwd) + self.lat_proj(lat) + self.bwd_proj(bwd))
        step_loss = (hidden - lat).pow(2).mean()
        new_aux = aux[idx] + step_loss
        converged = torch.tensor(iter_idx >= self.settle_iter, dtype=torch.bool, device=fwd.device)
        return hidden, 0.5 * hidden, 0.25 * hidden, converged, new_aux


class InputDrivenConvergingBlock(nn.Module):
    """Converges dynamically via a GPU norm check driven by input magnitude."""

    def __init__(self, dim: int, tol: float = 0.15) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim, bias=False)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)
        self.tol = tol

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        iter_idx = (tick - idx) // 2
        decay = 0.5 ** float(iter_idx)
        delta = decay * torch.tanh(
            self.fwd_proj(fwd) + 0.2 * self.lat_proj(lat) + 0.1 * self.bwd_proj(bwd)
        )
        hidden = lat + delta
        converged = (hidden - lat).abs().max() < self.tol
        return hidden, hidden, 0.25 * hidden, converged


class StackedAllStreamsBlock(nn.Module):
    """Exercises destination-indexed fwd, lat, and bwd lists including skip slots."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        fwd: List[torch.Tensor],
        lat: List[torch.Tensor],
        bwd: List[torch.Tensor],
        idx: int,
        tick: int,
    ):
        fwd_in = fwd[idx]
        lat_in = lat[idx]
        bwd_in = bwd[idx]

        # Read raw input fwd[0], lower lateral lat[0], own prev bwd[idx - 1],
        # and lower current-pass backward bwd[0] (when idx >= 2).
        raw_res = fwd[0] if idx > 0 else torch.zeros_like(fwd_in)
        lat_skip = lat[0] if idx > 0 else torch.zeros_like(fwd_in)
        own_bwd_prev = bwd[idx - 1] if idx > 0 else torch.zeros_like(fwd_in)
        low_bwd_cur = bwd[0] if idx >= 2 else torch.zeros_like(fwd_in)

        combined = (
            self.fwd_proj(fwd_in)
            + self.lat_proj(lat_in)
            + self.bwd_proj(bwd_in)
            + 0.1 * raw_res
            + 0.1 * lat_skip
            + 0.1 * own_bwd_prev
            + 0.1 * low_bwd_cur
        )
        hidden = torch.tanh(combined)
        return hidden, 0.5 * hidden, 0.25 * hidden


class StackedDownwardMaskProbeBlock(nn.Module):
    """Sums absolute values in all ineligible j > idx slots across fwd, lat, and bwd."""

    def __init__(self, dim: int, num_layers: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.num_layers = num_layers

    def forward(
        self,
        fwd: List[torch.Tensor],
        lat: List[torch.Tensor],
        bwd: List[torch.Tensor],
        idx: int,
        tick: int,
        leak_seen: List[torch.Tensor],
    ):
        fwd_in = fwd[idx]
        leak = leak_seen[idx]
        for slot in range(idx + 1, self.num_layers):
            leak = leak + fwd[slot].abs().sum() + lat[slot].abs().sum() + bwd[slot].abs().sum()

        hidden = torch.ones_like(fwd_in) * float(idx + 1) + 0.01 * torch.tanh(self.proj(fwd_in))
        return hidden, hidden, hidden, leak


class StackedConvergingBlock(nn.Module):
    """Destination-indexed stacked block with a convergence output."""

    def __init__(self, dim: int, settle_iter: int) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)
        self.settle_iter = settle_iter

    def forward(
        self,
        fwd: List[torch.Tensor],
        lat: List[torch.Tensor],
        bwd: List[torch.Tensor],
        idx: int,
        tick: int,
    ):
        fwd_in = fwd[idx]
        lat_in = lat[idx]
        bwd_in = bwd[idx]
        raw_res = fwd[0] if idx > 0 else torch.zeros_like(fwd_in)
        lat_skip = lat[0] if idx > 0 else torch.zeros_like(fwd_in)
        own_bwd = bwd[idx - 1] if idx > 0 else torch.zeros_like(fwd_in)

        hidden = torch.tanh(
            self.fwd_proj(fwd_in)
            + self.lat_proj(lat_in)
            + self.bwd_proj(bwd_in)
            + 0.1 * (raw_res + lat_skip + own_bwd)
        )
        iter_idx = (tick - idx) // 2
        converged = torch.tensor(iter_idx >= self.settle_iter, dtype=torch.bool, device=fwd_in.device)
        return hidden, 0.5 * hidden, 0.25 * hidden, converged


class StackedLateralEncoderBlock(nn.Module):
    """Encoder block receiving stacked laterals and emitting patch grids (B, P, D)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fwd_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.bwd_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: List[torch.Tensor],
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        hidden = torch.tanh(self.fwd_proj(fwd) + self.lat_proj(lat[idx]) + self.bwd_proj(bwd))
        return hidden, 0.5 * hidden, 0.25 * hidden


class MultiscaleDecoderTestBlock(nn.Module):
    """Top decoder layer fusing all encoder laterals and top forward via self-attention."""

    def __init__(self, dim: int, depth: int, num_heads: int, num_classes: int) -> None:
        super().__init__()
        fused_dim = dim * (depth + 1)
        self.multiscale_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, dim),
            nn.GELU(),
        )
        self.norm_attn = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn_pool = nn.Linear(dim, 1)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: List[torch.Tensor],
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        multiscale_tokens = torch.cat(lat[:idx] + [fwd], dim=-1)
        fused = self.multiscale_proj(multiscale_tokens)
        normed = self.norm_attn(fused)
        attn_out, _ = self.self_attn(normed, normed, normed, need_weights=False)
        decoder_state = self.norm_out(fused + attn_out)

        pool_weights = F.softmax(self.attn_pool(decoder_state), dim=1)
        pooled = (pool_weights * decoder_state).sum(dim=1)
        logits = self.classifier(pooled)
        return logits, decoder_state, decoder_state