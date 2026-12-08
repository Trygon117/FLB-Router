import copy
import pytest
import torch
import torch.nn as nn

from flb_router import FlbRouter
from tests.reference import python_wavefront_forward


class ParityFLBBlock(nn.Module):
    """Script-compatible FLB layer using forward, lateral, and backward signals."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ff_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim, bias=False)
        self.fb_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: torch.Tensor,
        tick: torch.Tensor,
    ):
        combined = self.ff_proj(fwd) + self.lat_proj(lat) + self.fb_proj(bwd)
        h = torch.tanh(combined)
        return h, 0.5 * h, 0.25 * h


def _devices():
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("num_layers,seq_len", [(1, 1), (1, 5), (4, 1), (5, 6)])
def test_forward_and_backward_parity(device: torch.device, num_layers: int, seq_len: int) -> None:
    torch.manual_seed(123)
    batch_size = 2
    dim = 12

    ref_layers = nn.ModuleList([ParityFLBBlock(dim) for _ in range(num_layers)]).to(device)
    router_layers = copy.deepcopy(ref_layers)
    router = FlbRouter(router_layers, seq_dim=1, keepdim=True, debug=False).to(device)

    x_ref = torch.randn(batch_size, seq_len, dim, device=device, requires_grad=True)
    x_rout = x_ref.detach().clone().requires_grad_(True)

    out_ref, lats_ref = python_wavefront_forward(ref_layers, x_ref, seq_dim=1, keepdim=True)
    out_rout, lats_rout = router(x_rout)

    assert out_rout.shape == out_ref.shape
    assert len(lats_rout) == len(lats_ref)
    assert torch.allclose(out_rout, out_ref, atol=1e-5, rtol=1e-5)

    for lat_r, lat_ref in zip(lats_rout, lats_ref):
        assert lat_r.shape == lat_ref.shape
        assert torch.allclose(lat_r, lat_ref, atol=1e-5, rtol=1e-5)

    loss_ref = out_ref.pow(2).mean() + sum(lat.pow(2).mean() for lat in lats_ref)
    loss_rout = out_rout.pow(2).mean() + sum(lat.pow(2).mean() for lat in lats_rout)

    loss_ref.backward()
    loss_rout.backward()

    assert x_rout.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_rout.grad, x_ref.grad, atol=1e-4, rtol=1e-4)

    for p_rout, p_ref in zip(router.parameters(), ref_layers.parameters()):
        assert p_rout.grad is not None and p_ref.grad is not None
        assert torch.allclose(p_rout.grad, p_ref.grad, atol=1e-4, rtol=1e-4)

class ScriptedDropoutBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(p=0.5)

    def forward(self, fwd, lat, bwd, idx, tick):
        h = self.drop(torch.tanh(self.proj(fwd + 0.5 * lat + 0.25 * bwd)))
        return h, h, h


class TraceOnlyDropoutBlock(nn.Module):
    """Uses a lambda so torch.jit.script fails and exercises the trace fallback."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(p=0.5)

    def forward(self, fwd, lat, bwd, idx, tick):
        half = lambda t: 0.5 * t
        h = self.drop(torch.tanh(self.proj(fwd + half(lat) + half(bwd))))
        return h, h, h


class IndexTickFLBBlock(nn.Module):
    """Branches on idx and tick without explicit type annotations."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, fwd, lat, bwd, idx, tick):
        if idx == 0:
            base = fwd + 0.2 * bwd
        else:
            base = fwd + 0.5 * lat + 0.3 * bwd

        if tick % 2 == 0:
            scale = 1.0 + 0.05 * tick.to(fwd.dtype)
        else:
            scale = 1.0 - 0.05 * tick.to(fwd.dtype)

        h = torch.tanh(self.proj(base)) * scale
        return h, h, h


class ResizingFLBBlock(nn.Module):
    """Layer whose forward, lateral, and backward outputs can have different widths."""

    def __init__(self, in_dim: int, fwd_out_dim: int, bwd_out_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, in_dim)
        self.fwd_head = nn.Linear(in_dim, fwd_out_dim)
        self.bwd_head = nn.Linear(in_dim, bwd_out_dim)

    def forward(self, fwd, lat, bwd, idx, tick):
        h = torch.tanh(self.in_proj(fwd + 0.5 * lat + 0.25 * bwd))
        return self.fwd_head(h), h, self.bwd_head(h)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "shape,seq_dim,keepdim",
    [
        ((2, 5, 10), 1, False),
        ((5, 2, 10), 0, True),
        ((5, 2, 10), 0, False),
        ((2, 5, 10), -2, True),
        ((2, 10, 5), -1, False),
    ],
)
def test_seq_dim_and_keepdim_variants(
    device: torch.device,
    shape: tuple,
    seq_dim: int,
    keepdim: bool,
) -> None:
    torch.manual_seed(7)
    dim = 10
    num_layers = 4

    ref_layers = nn.ModuleList([ParityFLBBlock(dim) for _ in range(num_layers)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), seq_dim=seq_dim, keepdim=keepdim).to(device)

    x_ref = torch.randn(shape, device=device, requires_grad=True)
    x_rout = x_ref.detach().clone().requires_grad_(True)

    out_ref, lats_ref = python_wavefront_forward(ref_layers, x_ref, seq_dim=seq_dim, keepdim=keepdim)
    out_rout, lats_rout = router(x_rout)

    assert out_rout.shape == out_ref.shape
    assert torch.allclose(out_rout, out_ref, atol=1e-5, rtol=1e-5)
    for lat_r, lat_ref in zip(lats_rout, lats_ref):
        assert lat_r.shape == lat_ref.shape
        assert torch.allclose(lat_r, lat_ref, atol=1e-5, rtol=1e-5)

    out_ref.pow(2).mean().backward()
    out_rout.pow(2).mean().backward()
    assert torch.allclose(x_rout.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "block_cls,expect_trace",
    [(ScriptedDropoutBlock, False), (TraceOnlyDropoutBlock, True)],
)
def test_train_eval_and_trace_fallback(
    device: torch.device,
    block_cls,
    expect_trace: bool,
) -> None:
    torch.manual_seed(11)
    dim = 32
    ref_layers = nn.ModuleList([block_cls(dim) for _ in range(3)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)
    x = torch.randn(4, 4, dim, device=device)

    # Train mode should apply stochastic dropout
    router.train()
    out_train_1, _ = router(x)
    out_train_2, _ = router(x)
    assert router._compiler._used_trace is expect_trace
    assert not torch.allclose(out_train_1, out_train_2)

    # Eval mode should disable dropout and match Python reference exactly
    router.eval()
    ref_layers.eval()
    with torch.no_grad():
        out_eval_1, _ = router(x)
        out_eval_2, _ = router(x)
        out_ref, _ = python_wavefront_forward(ref_layers, x)

    assert torch.allclose(out_eval_1, out_eval_2)
    assert torch.allclose(out_eval_1, out_ref, atol=1e-5, rtol=1e-5)

    # Switching back to train mode should turn dropout back on
    router.train()
    out_train_3, _ = router(x)
    assert not torch.allclose(out_train_3, out_eval_1)


@pytest.mark.parametrize("device", _devices())
def test_shared_weights_across_layers(device: torch.device) -> None:
    torch.manual_seed(21)
    dim = 12
    ref_shared = ParityFLBBlock(dim).to(device)
    rout_shared = copy.deepcopy(ref_shared)

    ref_layers = [ref_shared, ref_shared, ref_shared, ref_shared]
    router = FlbRouter([rout_shared, rout_shared, rout_shared, rout_shared]).to(device)

    assert len(list(router.parameters())) == len(list(rout_shared.parameters()))

    x_ref = torch.randn(2, 5, dim, device=device, requires_grad=True)
    x_rout = x_ref.detach().clone().requires_grad_(True)

    out_ref, lats_ref = python_wavefront_forward(ref_layers, x_ref)
    out_rout, lats_rout = router(x_rout)

    assert len(set(router._compiler._compiled)) == 1
    assert torch.allclose(out_rout, out_ref, atol=1e-5, rtol=1e-5)
    for lat_r, lat_ref in zip(lats_rout, lats_ref):
        assert torch.allclose(lat_r, lat_ref, atol=1e-5, rtol=1e-5)

    out_ref.pow(2).mean().backward()
    out_rout.pow(2).mean().backward()

    assert torch.allclose(x_rout.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    for p_rout, p_ref in zip(rout_shared.parameters(), ref_shared.parameters()):
        assert torch.allclose(p_rout.grad, p_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_idx_and_tick_branching(device: torch.device) -> None:
    torch.manual_seed(33)
    dim = 12
    ref_layers = nn.ModuleList([IndexTickFLBBlock(dim) for _ in range(4)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)

    x_ref = torch.randn(2, 5, dim, device=device, requires_grad=True)
    x_rout = x_ref.detach().clone().requires_grad_(True)

    out_ref, lats_ref = python_wavefront_forward(ref_layers, x_ref)
    out_rout, lats_rout = router(x_rout)

    assert router._compiler._used_trace is False
    assert torch.allclose(out_rout, out_ref, atol=1e-5, rtol=1e-5)
    for lat_r, lat_ref in zip(lats_rout, lats_ref):
        assert torch.allclose(lat_r, lat_ref, atol=1e-5, rtol=1e-5)

    out_ref.sum().backward()
    out_rout.sum().backward()
    assert torch.allclose(x_rout.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_varying_layer_dimensions(device: torch.device) -> None:
    torch.manual_seed(44)
    ref_layers = nn.ModuleList(
        [
            ResizingFLBBlock(in_dim=8, fwd_out_dim=16, bwd_out_dim=8),
            ResizingFLBBlock(in_dim=16, fwd_out_dim=12, bwd_out_dim=8),
            ResizingFLBBlock(in_dim=12, fwd_out_dim=6, bwd_out_dim=16),
        ]
    ).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)

    x_ref = torch.randn(2, 5, 8, device=device, requires_grad=True)
    x_rout = x_ref.detach().clone().requires_grad_(True)

    out_ref, lats_ref = python_wavefront_forward(ref_layers, x_ref)
    out_rout, lats_rout = router(x_rout)

    assert out_rout.shape == (2, 5, 6)
    assert [lat.shape for lat in lats_rout] == [(2, 1, 8), (2, 1, 16), (2, 1, 12)]
    assert torch.allclose(out_rout, out_ref, atol=1e-5, rtol=1e-5)
    for lat_r, lat_ref in zip(lats_rout, lats_ref):
        assert torch.allclose(lat_r, lat_ref, atol=1e-5, rtol=1e-5)

    out_ref.pow(2).mean().backward()
    out_rout.pow(2).mean().backward()
    assert torch.allclose(x_rout.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        FlbRouter([])

    router = FlbRouter([ParityFLBBlock(8)], seq_dim=1)
    with pytest.raises(ValueError):
        router(torch.randn(8))

    with pytest.raises(ValueError):
        router(torch.randn(2, 0, 8))

    bad_pos = FlbRouter([ParityFLBBlock(8)], seq_dim=3)
    with pytest.raises(ValueError):
        bad_pos(torch.randn(2, 4, 8))

    bad_neg = FlbRouter([ParityFLBBlock(8)], seq_dim=-4)
    with pytest.raises(ValueError):
        bad_neg(torch.randn(2, 4, 8))