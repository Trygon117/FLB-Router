import copy
import pytest
import torch
import torch.nn as nn

from flb_router import FlbRouter
from tests.blocks import (
    ConvergingFLBBlock,
    CustomVarsFLBBlock,
    DownwardMaskProbeBlock,
    IndexTickFLBBlock,
    InputDrivenConvergingBlock,
    MultiscaleDecoderTestBlock,
    ParityFLBBlock,
    ResizingFLBBlock,
    ScriptedDropoutBlock,
    StackedAllStreamsBlock,
    StackedConvergingBlock,
    StackedDownwardMaskProbeBlock,
    StackedLateralEncoderBlock,
    UnscriptableBlock,
)
from tests.helpers import (
    assert_backward_parity,
    assert_parity_outputs,
    assert_tensor_lists_close,
    clone_parity_input,
    get_test_devices,
    make_parity_inputs,
    state_loss,
)
from tests.reference import python_wavefront_forward


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("num_layers,seq_len", [(1, 1), (1, 5), (4, 1), (5, 6)])
def test_forward_and_backward_parity(device: torch.device, num_layers: int, seq_len: int) -> None:
    torch.manual_seed(123)
    ref_layers = nn.ModuleList([ParityFLBBlock(12) for _ in range(num_layers)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), seq_dim=1, keepdim=True).to(device)
    ref_x, router_x = make_parity_inputs((2, seq_len, 12), device)

    ref_out = python_wavefront_forward(ref_layers, ref_x, seq_dim=1, keepdim=True)
    router_out = router(router_x)

    assert router.last_iters() == [1] * seq_len
    assert router.last_ticks() == 2 * seq_len + num_layers - 2
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        state_loss(ref_out),
        state_loss(router_out),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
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
    ref_layers = nn.ModuleList([ParityFLBBlock(10) for _ in range(4)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), seq_dim=seq_dim, keepdim=keepdim).to(device)
    ref_x, router_x = make_parity_inputs(shape, device)

    ref_out = python_wavefront_forward(ref_layers, ref_x, seq_dim=seq_dim, keepdim=keepdim)
    router_out = router(router_x)

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_train_eval_mode_switching(device: torch.device) -> None:
    torch.manual_seed(11)
    ref_layers = nn.ModuleList([ScriptedDropoutBlock(32) for _ in range(3)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)
    x = torch.randn(4, 4, 32, device=device)

    router.train()
    train_out_1 = router(x)[0]
    train_out_2 = router(x)[0]
    assert not torch.allclose(train_out_1, train_out_2)

    router.eval()
    ref_layers.eval()
    with torch.no_grad():
        eval_out_1 = router(x)[0]
        eval_out_2 = router(x)[0]
        ref_out = python_wavefront_forward(ref_layers, x)[0]

    assert torch.allclose(eval_out_1, eval_out_2)
    assert torch.allclose(eval_out_1, ref_out, atol=1e-5, rtol=1e-5)

    router.train()
    train_out_3 = router(x)[0]
    assert not torch.allclose(train_out_3, eval_out_1)


def test_unscriptable_layer_raises_runtime_error() -> None:
    router = FlbRouter([UnscriptableBlock(8)])
    with pytest.raises(RuntimeError, match="Failed to compile layer 0"):
        router(torch.randn(2, 3, 8))


@pytest.mark.parametrize("device", get_test_devices())
def test_replacing_layer_triggers_recompile(device: torch.device) -> None:
    """Swapping a layer inside router.layers must invalidate the compiler cache."""
    torch.manual_seed(19)
    ref_layers = nn.ModuleList([ParityFLBBlock(10) for _ in range(3)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)

    x_init = torch.randn(2, 4, 10, device=device)
    with torch.no_grad():
        before_swap = router(x_init)[0].clone()

    replacement = ParityFLBBlock(10).to(device)
    ref_layers[1] = replacement
    router.layers[1] = copy.deepcopy(replacement)

    ref_x, router_x = clone_parity_input(x_init.clone())
    ref_out = python_wavefront_forward(ref_layers, ref_x)
    router_out = router(router_x)

    assert not torch.allclose(router_out[0], before_swap)
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_shared_weights_across_layers(device: torch.device) -> None:
    torch.manual_seed(21)
    ref_shared = ParityFLBBlock(12).to(device)
    router_shared = copy.deepcopy(ref_shared)

    ref_layers = [ref_shared] * 4
    router = FlbRouter([router_shared] * 4).to(device)

    assert len(list(router.parameters())) == len(list(router_shared.parameters()))

    ref_x, router_x = make_parity_inputs((2, 5, 12), device)
    ref_out = python_wavefront_forward(ref_layers, ref_x)
    router_out = router(router_x)

    assert len(set(router._compiler._compiled)) == 1
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_shared.parameters(),
        router_shared.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_idx_and_tick_branching(device: torch.device) -> None:
    torch.manual_seed(33)
    ref_layers = nn.ModuleList([IndexTickFLBBlock(12) for _ in range(4)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)
    ref_x, router_x = make_parity_inputs((2, 5, 12), device)

    ref_out = python_wavefront_forward(ref_layers, ref_x)
    router_out = router(router_x)

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].sum(),
        router_out[0].sum(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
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
    ref_x, router_x = make_parity_inputs((2, 5, 8), device)

    ref_out = python_wavefront_forward(ref_layers, ref_x)
    router_out = router(router_x)

    assert router_out[0].shape == (2, 5, 6)
    assert [t.shape for t in router_out[1]] == [(2, 1, 8), (2, 1, 16), (2, 1, 12)]
    assert [t.shape for t in router_out[2]] == [(2, 1, 8), (2, 1, 8), (2, 1, 16)]
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_chunked_state_resumption(device: torch.device) -> None:
    """Running a 6-step sequence in two 3-step chunks matches one full pass."""
    torch.manual_seed(55)
    base_layers = nn.ModuleList([ParityFLBBlock(12) for _ in range(4)]).to(device)
    router_full = FlbRouter(base_layers).to(device)
    router_chunk = FlbRouter(copy.deepcopy(base_layers)).to(device)
    x_full, x_chunk = make_parity_inputs((2, 6, 12), device)

    full_out = router_full(x_full)
    chunk_1_out, lats_1, bwds_1 = router_chunk(x_chunk[:, :3])
    chunk_2_out, lats_2, bwds_2 = router_chunk(
        x_chunk[:, 3:], init_laterals=lats_1, init_backwards=bwds_1
    )
    chunked_out = (torch.cat([chunk_1_out, chunk_2_out], dim=1), lats_2, bwds_2)

    assert_parity_outputs(chunked_out, full_out)
    assert_backward_parity(
        full_out[0].pow(2).mean(),
        chunked_out[0].pow(2).mean(),
        x_full,
        x_chunk,
        router_full.parameters(),
        router_chunk.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_custom_vars_upward_skips_and_resumption(device: torch.device) -> None:
    torch.manual_seed(77)
    num_layers = 5
    layer_vars = {"aux": 0, "skip": "like_input"}
    ref_layers = nn.ModuleList([CustomVarsFLBBlock(10, num_layers) for _ in range(num_layers)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), layer_vars=layer_vars).to(device)
    ref_x, router_x = make_parity_inputs((2, 6, 10), device)

    ref_out = python_wavefront_forward(ref_layers, ref_x, layer_vars=layer_vars)
    router_out = router(router_x)

    assert all(tensor.ndim == 0 for tensor in router_out[3])
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean() + sum(ref_out[3]),
        router_out[0].pow(2).mean() + sum(router_out[3]),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )

    with torch.no_grad():
        c1_out, lats_1, bwds_1, aux_1, skip_1 = router(router_x[:, :3])
        c2_out, _, _, aux_2, _ = router(
            router_x[:, 3:],
            init_laterals=lats_1,
            init_backwards=bwds_1,
            init_vars={"aux": aux_1, "skip": skip_1},
        )
        assert torch.allclose(torch.cat([c1_out, c2_out], dim=1), router_out[0], atol=1e-5, rtol=1e-5)
        assert_tensor_lists_close(aux_2, router_out[3])


@pytest.mark.parametrize("device", get_test_devices())
def test_downward_custom_var_slots_are_zero_masked(device: torch.device) -> None:
    torch.manual_seed(88)
    layers = [DownwardMaskProbeBlock(8, 4) for _ in range(4)]
    router = FlbRouter(layers, layer_vars={"probe": "like_input", "leak_seen": 0}).to(device)

    with torch.no_grad():
        leak_seen = router(torch.randn(2, 5, 8, device=device))[4]

    for layer_idx, leaked in enumerate(leak_seen):
        assert leaked.item() == 0.0, f"Layer {layer_idx} saw non-zero downward var: {leaked.item()}"


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize(
    "converge_fraction,expected_iters",
    [
        (1.0, 4),   # Layers settle at iter 1, 2, 3, 2 so all agree at iter 3 (4 iters)
        (0.5, 3),   # 2 of 4 agree at iter 2 (3 iters)
        (0.25, 2),  # 1 of 4 agrees at iter 1 (2 iters)
        (None, 7),  # Halting disabled, runs all max_iters=7
        (0.0, 7),   # Halting disabled, runs all max_iters=7
    ],
)
def test_convergence_fractions_and_rollback_gradients(
    device: torch.device,
    converge_fraction,
    expected_iters: int,
) -> None:
    torch.manual_seed(101)
    settle_iters = [1, 2, 3, 2]
    layer_vars = {"aux": 0}
    ref_layers = nn.ModuleList([ConvergingFLBBlock(12, s) for s in settle_iters]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), layer_vars=layer_vars).to(device)
    ref_x, router_x = make_parity_inputs((2, 1, 12), device)

    ref_out = python_wavefront_forward(
        ref_layers, ref_x, layer_vars=layer_vars, max_iters=7, converge_fraction=converge_fraction
    )
    router_out = router(router_x, max_iters=7, converge_fraction=converge_fraction)

    assert router.last_iters() == [expected_iters]
    assert router.last_ticks() == 2 * expected_iters + len(settle_iters) - 2
    assert_parity_outputs(router_out, ref_out)

    # Gradients must still match when speculative passes are rolled back on GPU.
    assert_backward_parity(
        ref_out[0].pow(2).mean() + sum(ref_out[3]),
        router_out[0].pow(2).mean() + sum(router_out[3]),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_convergence_multi_token_carryover_and_dynamic_halting(device: torch.device) -> None:
    torch.manual_seed(202)
    ref_layers = nn.ModuleList([InputDrivenConvergingBlock(10, tol=0.12) for _ in range(4)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers)).to(device)

    # Different input norms make tokens settle at different iteration counts.
    raw_x = torch.randn(2, 3, 10, device=device)
    raw_x[:, 0] *= 0.05
    raw_x[:, 1] *= 3.0
    raw_x[:, 2] *= 1.0
    ref_x, router_x = clone_parity_input(raw_x)

    ref_out = python_wavefront_forward(ref_layers, ref_x, max_iters=8, converge_fraction=1.0)
    router_out = router(router_x, max_iters=8, converge_fraction=1.0)

    iters = router.last_iters()
    assert len(iters) == 3
    assert all(1 <= count <= 8 for count in iters)
    assert iters[0] < iters[1]

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_convergence_layer_switches_between_max_iters_one_and_many(device: torch.device) -> None:
    """The same FlbRouter can alternate between max_iters=1 and settling mode."""
    torch.manual_seed(303)
    layer_vars = {"aux": 0}
    ref_layers = nn.ModuleList([ConvergingFLBBlock(10, 2) for _ in range(4)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), layer_vars=layer_vars).to(device)
    x = torch.randn(2, 4, 10, device=device)

    ref_out_1 = python_wavefront_forward(ref_layers, x, layer_vars=layer_vars, max_iters=1)
    router_out_1 = router(x, max_iters=1)
    assert router.last_iters() == [1, 1, 1, 1]
    assert_parity_outputs(router_out_1, ref_out_1)

    ref_out_6 = python_wavefront_forward(
        ref_layers, x, layer_vars=layer_vars, max_iters=6, converge_fraction=1.0
    )
    router_out_6 = router(x, max_iters=6, converge_fraction=1.0)
    assert router.last_iters() == [3, 3, 3, 3]
    assert_parity_outputs(router_out_6, ref_out_6)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("shared", [False, True])
def test_convergence_serial_fallbacks(device: torch.device, shared: bool) -> None:
    """Tests single-layer and shared-weight serial fallback paths under convergence."""
    torch.manual_seed(404)
    if shared:
        ref_block = InputDrivenConvergingBlock(10, tol=0.12).to(device)
        router_block = copy.deepcopy(ref_block)
        ref_layers = [ref_block] * 3
        ref_params = ref_block.parameters()
        router = FlbRouter([router_block] * 3).to(device)
    else:
        ref_layers = nn.ModuleList([InputDrivenConvergingBlock(10, tol=0.12)]).to(device)
        ref_params = ref_layers.parameters()
        router = FlbRouter(copy.deepcopy(ref_layers)).to(device)

    ref_x, router_x = make_parity_inputs((2, 2, 10), device)
    ref_out = python_wavefront_forward(ref_layers, ref_x, max_iters=6, converge_fraction=1.0)
    router_out = router(router_x, max_iters=6, converge_fraction=1.0)

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_params,
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_stacked_streams_parity_and_chunked_resumption(device: torch.device) -> None:
    torch.manual_seed(505)
    stack_opts = dict(stack_forwards=True, stack_laterals=True, stack_backwards=True)
    ref_layers = nn.ModuleList([StackedAllStreamsBlock(10) for _ in range(5)]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), **stack_opts).to(device)
    ref_x, router_x = make_parity_inputs((2, 6, 10), device)

    ref_out = python_wavefront_forward(ref_layers, ref_x, **stack_opts)
    router_out = router(router_x)

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        state_loss(ref_out),
        state_loss(router_out),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )

    with torch.no_grad():
        c1_out, lats_1, bwds_1 = router(router_x[:, :3])
        c2_out, _, bwds_2 = router(router_x[:, 3:], init_laterals=lats_1, init_backwards=bwds_1)
        assert torch.allclose(torch.cat([c1_out, c2_out], dim=1), router_out[0], atol=1e-5, rtol=1e-5)
        assert_tensor_lists_close(bwds_2, router_out[2])


@pytest.mark.parametrize("device", get_test_devices())
def test_stacked_streams_downward_slots_are_zero_masked(device: torch.device) -> None:
    torch.manual_seed(606)
    layers = [StackedDownwardMaskProbeBlock(8, 4) for _ in range(4)]
    router = FlbRouter(
        layers,
        layer_vars={"leak_seen": 0},
        stack_forwards=True,
        stack_laterals=True,
        stack_backwards=True,
    ).to(device)

    with torch.no_grad():
        leak_seen = router(torch.randn(2, 5, 8, device=device))[3]

    for layer_idx, leaked in enumerate(leak_seen):
        assert leaked.item() == 0.0, f"Layer {layer_idx} saw non-zero j > idx slot: {leaked.item()}"


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("num_layers,converge_fraction", [(1, 1.0), (4, 1.0), (4, 0.5)])
def test_stacked_streams_with_convergence_and_rollback(
    device: torch.device,
    num_layers: int,
    converge_fraction: float,
) -> None:
    torch.manual_seed(707)
    stack_opts = dict(stack_forwards=True, stack_laterals=True, stack_backwards=True)
    settle_iters = [1, 2, 3, 2][:num_layers]
    ref_layers = nn.ModuleList([StackedConvergingBlock(10, s) for s in settle_iters]).to(device)
    router = FlbRouter(copy.deepcopy(ref_layers), **stack_opts).to(device)
    ref_x, router_x = make_parity_inputs((2, 2, 10), device)

    ref_out = python_wavefront_forward(
        ref_layers, ref_x, max_iters=6, converge_fraction=converge_fraction, **stack_opts
    )
    router_out = router(router_x, max_iters=6, converge_fraction=converge_fraction)

    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


@pytest.mark.parametrize("device", get_test_devices())
def test_heterogeneous_multiscale_decoder_stack(device: torch.device) -> None:
    """Encoder stack plus top MultiscaleDecoder using stack_laterals=True and mixed shapes."""
    torch.manual_seed(808)
    depth, batch, steps, patches, dim, num_heads, num_classes = 3, 2, 5, 8, 16, 4, 10
    ref_layers = nn.ModuleList(
        [StackedLateralEncoderBlock(dim) for _ in range(depth)]
        + [MultiscaleDecoderTestBlock(dim, depth, num_heads, num_classes)]
    ).to(device)
    router = FlbRouter(
        copy.deepcopy(ref_layers), seq_dim=1, keepdim=False, stack_laterals=True
    ).to(device)
    ref_x, router_x = make_parity_inputs((batch, steps, patches, dim), device)

    ref_out = python_wavefront_forward(
        ref_layers, ref_x, seq_dim=1, keepdim=False, stack_laterals=True
    )
    router_out = router(router_x)

    assert router_out[0].shape == (batch, steps, num_classes)
    assert [t.shape for t in router_out[1]] == [(batch, patches, dim)] * (depth + 1)
    assert [t.shape for t in router_out[2]] == [(batch, patches, dim)] * (depth + 1)
    assert_parity_outputs(router_out, ref_out)
    assert_backward_parity(
        ref_out[0].pow(2).mean(),
        router_out[0].pow(2).mean(),
        ref_x,
        router_x,
        ref_layers.parameters(),
        router.parameters(),
    )


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        FlbRouter([])

    with pytest.raises(ValueError):
        FlbRouter([ParityFLBBlock(8)], layer_vars={"bad": (32,)})  # type: ignore[dict-item]

    router = FlbRouter([ParityFLBBlock(8)], seq_dim=1, layer_vars={"aux": 0})
    with pytest.raises(ValueError):
        router(torch.randn(8))
    with pytest.raises(ValueError):
        router(torch.randn(2, 0, 8))
    with pytest.raises(ValueError):
        router(torch.randn(2, 3, 8), max_iters=0)
    with pytest.raises(ValueError):
        router(torch.randn(2, 3, 8), max_iters=3, converge_fraction=1.5)
    with pytest.raises(ValueError):
        router(torch.randn(2, 3, 8), max_iters=3, converge_fraction=-0.1)
    with pytest.raises(ValueError):
        router(torch.randn(2, 3, 8), init_laterals=[torch.zeros(2, 1, 8), torch.zeros(2, 1, 8)])
    with pytest.raises(ValueError):
        router(torch.randn(2, 3, 8), init_vars={"unknown": [torch.zeros(())]})

    with pytest.raises(ValueError):
        FlbRouter([ParityFLBBlock(8)], seq_dim=3)(torch.randn(2, 4, 8))
    with pytest.raises(ValueError):
        FlbRouter([ParityFLBBlock(8)], seq_dim=-4)(torch.randn(2, 4, 8))