from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn

VarSpec = Union[int, float, str]


@dataclass
class _StackFlags:
    forwards: bool
    laterals: bool
    backwards: bool
    zero: torch.Tensor


class _PassState:
    """Stores per-layer outputs for a single wavefront pass."""

    def __init__(self, num_layers: int, num_vars: int) -> None:
        self.forwards: List[Optional[torch.Tensor]] = [None] * num_layers
        self.laterals: List[Optional[torch.Tensor]] = [None] * num_layers
        self.backwards: List[Optional[torch.Tensor]] = [None] * num_layers
        self.custom: List[List[Optional[torch.Tensor]]] = [
            [None] * num_layers for _ in range(num_vars)
        ]
        self.x_in: Optional[torch.Tensor] = None


def _slice_token(x: torch.Tensor, seq_dim: int, step: int, keepdim: bool) -> torch.Tensor:
    return x.narrow(seq_dim, step, 1) if keepdim else x.select(seq_dim, step)


def _combine_outputs(
    outputs: List[torch.Tensor],
    seq_dim: int,
    keepdim: bool,
) -> torch.Tensor:
    return torch.cat(outputs, dim=seq_dim) if keepdim else torch.stack(outputs, dim=seq_dim)


def _init_custom_vars(
    x: torch.Tensor,
    sample_token: torch.Tensor,
    num_layers: int,
    layer_vars: Optional[Dict[str, VarSpec]],
    init_vars: Optional[Dict[str, Sequence[torch.Tensor]]],
) -> Tuple[List[List[torch.Tensor]], List[torch.Tensor]]:
    var_specs = layer_vars or {}
    vars_grid: List[List[torch.Tensor]] = []
    var_zeros: List[torch.Tensor] = []

    for name, spec in var_specs.items():
        override = init_vars.get(name) if init_vars is not None else None
        if override is not None:
            row = list(override)
            zero_tensor = torch.zeros_like(row[0]).detach()
            vars_grid.append(row)
            var_zeros.append(zero_tensor)
        else:
            if spec == "like_input":
                zero_tensor = torch.zeros_like(sample_token)
                init_tensor = zero_tensor
            else:
                zero_tensor = torch.zeros((), dtype=x.dtype, device=x.device)
                init_tensor = (
                    zero_tensor
                    if spec == 0
                    else torch.full((), float(spec), dtype=x.dtype, device=x.device)
                )
            vars_grid.append([init_tensor] * num_layers)
            var_zeros.append(zero_tensor)

    return vars_grid, var_zeros


def _pack_stream_inputs(
    layer_idx: int,
    pass_idx: int,
    num_layers: int,
    fwd_in: torch.Tensor,
    lat_in: torch.Tensor,
    bwd_in: torch.Tensor,
    init_backwards: Optional[Sequence[torch.Tensor]],
    stack_flags: _StackFlags,
    passes: List[_PassState],
) -> Tuple[Any, Any, Any]:
    """Pack direct tensors or destination-indexed stacked lists for a layer."""
    cur_pass = passes[pass_idx]

    if stack_flags.forwards:
        fwd_list: List[torch.Tensor] = []
        for slot in range(num_layers):
            if slot == 0:
                assert cur_pass.x_in is not None
                fwd_list.append(cur_pass.x_in)
            elif slot <= layer_idx:
                lower_fwd = cur_pass.forwards[slot - 1]
                assert lower_fwd is not None
                fwd_list.append(lower_fwd)
            else:
                fwd_list.append(stack_flags.zero)
        fwd_arg: Any = fwd_list
    else:
        fwd_arg = fwd_in

    if stack_flags.laterals:
        lat_list: List[torch.Tensor] = []
        for slot in range(num_layers):
            if slot < layer_idx:
                lower_lat = cur_pass.laterals[slot]
                assert lower_lat is not None
                lat_list.append(lower_lat)
            elif slot == layer_idx:
                lat_list.append(lat_in)
            else:
                lat_list.append(stack_flags.zero)
        lat_arg: Any = lat_list
    else:
        lat_arg = lat_in

    if stack_flags.backwards:
        bwd_list: List[torch.Tensor] = []
        for slot in range(num_layers):
            if slot < layer_idx - 1:
                lower_bwd = cur_pass.backwards[slot + 1]
                assert lower_bwd is not None
                bwd_list.append(lower_bwd)
            elif slot == layer_idx - 1:
                if pass_idx > 0:
                    prev_own_bwd = passes[pass_idx - 1].backwards[layer_idx]
                    assert prev_own_bwd is not None
                    bwd_list.append(prev_own_bwd)
                elif init_backwards is not None:
                    bwd_list.append(init_backwards[layer_idx])
                else:
                    bwd_list.append(torch.zeros_like(fwd_in))
            elif slot == layer_idx:
                bwd_list.append(bwd_in)
            else:
                bwd_list.append(stack_flags.zero)
        bwd_arg: Any = bwd_list
    else:
        bwd_arg = bwd_in

    return fwd_arg, lat_arg, bwd_arg


def _pack_custom_vars(
    layer_idx: int,
    pass_idx: int,
    num_layers: int,
    num_vars: int,
    init_vars_grid: List[List[torch.Tensor]],
    var_zeros: List[torch.Tensor],
    passes: List[_PassState],
) -> List[List[torch.Tensor]]:
    """Pack masked custom variable lists (j < idx current pass, j == idx previous, j > idx zero)."""
    cur_pass = passes[pass_idx]
    custom_inputs: List[List[torch.Tensor]] = []

    for var_idx in range(num_vars):
        var_list: List[torch.Tensor] = []
        for slot in range(num_layers):
            if slot < layer_idx:
                lower_val = cur_pass.custom[var_idx][slot]
                assert lower_val is not None
                var_list.append(lower_val)
            elif slot == layer_idx:
                if pass_idx == 0:
                    var_list.append(init_vars_grid[var_idx][layer_idx])
                else:
                    prev_val = passes[pass_idx - 1].custom[var_idx][layer_idx]
                    assert prev_val is not None
                    var_list.append(prev_val)
            else:
                var_list.append(var_zeros[var_idx])
        custom_inputs.append(var_list)

    return custom_inputs


def _run_layer_step(
    layers: Sequence[nn.Module],
    layer_idx: int,
    pass_idx: int,
    layer0_in: Optional[torch.Tensor],
    init_laterals: Optional[Sequence[torch.Tensor]],
    init_backwards: Optional[Sequence[torch.Tensor]],
    init_vars_grid: List[List[torch.Tensor]],
    var_zeros: List[torch.Tensor],
    stack_flags: _StackFlags,
    passes: List[_PassState],
    require_conv: bool,
) -> Optional[torch.Tensor]:
    num_layers = len(layers)
    num_vars = len(var_zeros)
    cur_pass = passes[pass_idx]
    tick = layer_idx + 2 * pass_idx

    if layer_idx == 0:
        assert layer0_in is not None
        fwd_in = layer0_in
        cur_pass.x_in = layer0_in
    else:
        prev_fwd = cur_pass.forwards[layer_idx - 1]
        assert prev_fwd is not None
        fwd_in = prev_fwd

    if pass_idx == 0:
        lat_in = init_laterals[layer_idx] if init_laterals is not None else torch.zeros_like(fwd_in)
    else:
        prev_lat = passes[pass_idx - 1].laterals[layer_idx]
        assert prev_lat is not None
        lat_in = prev_lat

    if layer_idx == num_layers - 1:
        bwd_in = torch.zeros_like(fwd_in)
    elif pass_idx == 0:
        bwd_in = (
            init_backwards[layer_idx + 1]
            if init_backwards is not None
            else torch.zeros_like(fwd_in)
        )
    else:
        above_bwd = passes[pass_idx - 1].backwards[layer_idx + 1]
        assert above_bwd is not None
        bwd_in = above_bwd

    fwd_arg, lat_arg, bwd_arg = _pack_stream_inputs(
        layer_idx, pass_idx, num_layers, fwd_in, lat_in, bwd_in,
        init_backwards, stack_flags, passes,
    )
    custom_inputs = _pack_custom_vars(
        layer_idx, pass_idx, num_layers, num_vars, init_vars_grid, var_zeros, passes,
    )

    outputs = layers[layer_idx](fwd_arg, lat_arg, bwd_arg, layer_idx, tick, *custom_inputs)
    has_conv = len(outputs) == (4 + num_vars)
    if require_conv and not has_conv:
        raise ValueError(
            f"Layer {layer_idx} must return {4 + num_vars} outputs when max_iters > 1."
        )

    cur_pass.forwards[layer_idx] = outputs[0]
    cur_pass.laterals[layer_idx] = outputs[1]
    cur_pass.backwards[layer_idx] = outputs[2]
    custom_offset = 4 if has_conv else 3
    for var_idx in range(num_vars):
        cur_pass.custom[var_idx][layer_idx] = outputs[custom_offset + var_idx]

    return outputs[3] if has_conv else None


def _finalize_pass(
    pass_state: _PassState,
    num_vars: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]]]:
    laterals = [tensor for tensor in pass_state.laterals if tensor is not None]
    backwards = [tensor for tensor in pass_state.backwards if tensor is not None]
    custom = [
        [tensor for tensor in pass_state.custom[var_idx] if tensor is not None]
        for var_idx in range(num_vars)
    ]
    return laterals, backwards, custom


def _run_single_pass(
    layers: Sequence[nn.Module],
    x: torch.Tensor,
    seq_dim: int,
    keepdim: bool,
    init_laterals: Optional[Sequence[torch.Tensor]],
    init_backwards: Optional[Sequence[torch.Tensor]],
    init_vars_grid: List[List[torch.Tensor]],
    var_zeros: List[torch.Tensor],
    stack_flags: _StackFlags,
) -> Tuple[Any, ...]:
    num_layers = len(layers)
    num_vars = len(var_zeros)
    seq_len = x.size(seq_dim)
    total_ticks = 2 * seq_len + num_layers - 2

    passes = [_PassState(num_layers, num_vars) for _ in range(seq_len)]
    top_outputs: List[Optional[torch.Tensor]] = [None] * seq_len

    for tick in range(total_ticks):
        for layer_idx in range(num_layers):
            if tick < layer_idx or ((tick - layer_idx) % 2 != 0):
                continue
            step = (tick - layer_idx) // 2
            if step >= seq_len:
                continue

            layer0_in = _slice_token(x, seq_dim, step, keepdim) if layer_idx == 0 else None
            _run_layer_step(
                layers, layer_idx, step, layer0_in,
                init_laterals, init_backwards, init_vars_grid, var_zeros,
                stack_flags, passes, require_conv=False,
            )
            if layer_idx == num_layers - 1:
                top_outputs[step] = passes[step].forwards[layer_idx]

    top_tensors = [out for out in top_outputs if out is not None]
    sequence_out = _combine_outputs(top_tensors, seq_dim, keepdim)
    final_laterals, final_backwards, final_custom = _finalize_pass(passes[-1], num_vars)
    return (sequence_out, final_laterals, final_backwards, *final_custom)


def _run_settling_passes(
    layers: Sequence[nn.Module],
    x: torch.Tensor,
    seq_dim: int,
    keepdim: bool,
    init_laterals: Optional[Sequence[torch.Tensor]],
    init_backwards: Optional[Sequence[torch.Tensor]],
    init_vars_grid: List[List[torch.Tensor]],
    var_zeros: List[torch.Tensor],
    stack_flags: _StackFlags,
    max_iters: int,
    converge_fraction: Optional[float],
) -> Tuple[Any, ...]:
    num_layers = len(layers)
    num_vars = len(var_zeros)
    seq_len = x.size(seq_dim)

    fraction = 0.0 if converge_fraction is None else float(converge_fraction)
    check_conv = fraction > 0.0
    required_votes = (
        max(1, math.ceil(fraction * num_layers - 1e-9)) if check_conv else num_layers + 1
    )

    laterals: Optional[List[torch.Tensor]] = (
        list(init_laterals) if init_laterals is not None else None
    )
    backwards: Optional[List[torch.Tensor]] = (
        list(init_backwards) if init_backwards is not None else None
    )
    vars_grid: List[List[torch.Tensor]] = [list(row) for row in init_vars_grid]
    settled_outputs: List[torch.Tensor] = []

    for step in range(seq_len):
        token_x = _slice_token(x, seq_dim, step, keepdim)
        passes = [_PassState(num_layers, num_vars) for _ in range(max_iters)]
        best_iter = max_iters - 1

        for iter_idx in range(max_iters):
            conv_flags: List[torch.Tensor] = []
            for layer_idx in range(num_layers):
                flag = _run_layer_step(
                    layers, layer_idx, iter_idx, token_x if layer_idx == 0 else None,
                    laterals, backwards, vars_grid, var_zeros,
                    stack_flags, passes, require_conv=True,
                )
                assert flag is not None
                conv_flags.append(flag)

            if check_conv:
                votes = sum(1 for flag in conv_flags if bool(flag.to(torch.bool).item()))
                if votes >= required_votes:
                    best_iter = iter_idx
                    break

        top_out = passes[best_iter].forwards[num_layers - 1]
        assert top_out is not None
        settled_outputs.append(top_out)
        laterals, backwards, vars_grid = _finalize_pass(passes[best_iter], num_vars)

    sequence_out = _combine_outputs(settled_outputs, seq_dim, keepdim)
    assert laterals is not None and backwards is not None
    return (sequence_out, laterals, backwards, *vars_grid)


def python_wavefront_forward(
    layers: Sequence[nn.Module],
    x: torch.Tensor,
    seq_dim: int = 1,
    keepdim: bool = True,
    init_laterals: Optional[Sequence[torch.Tensor]] = None,
    init_backwards: Optional[Sequence[torch.Tensor]] = None,
    layer_vars: Optional[Dict[str, VarSpec]] = None,
    init_vars: Optional[Dict[str, Sequence[torch.Tensor]]] = None,
    max_iters: int = 1,
    converge_fraction: Optional[float] = 1.0,
    stack_forwards: bool = False,
    stack_laterals: bool = False,
    stack_backwards: bool = False,
) -> Tuple[Any, ...]:
    """Pure Python reference implementation of the V2 FLB wavefront loop."""
    if not layers:
        raise ValueError("Expected at least one layer.")
    if x.ndim < 2:
        raise ValueError(f"Expected input with at least 2 dimensions, got shape {tuple(x.shape)}.")
    if max_iters < 1:
        raise ValueError("max_iters must be >= 1.")

    norm_seq_dim = seq_dim if seq_dim >= 0 else x.ndim + seq_dim
    if not (0 <= norm_seq_dim < x.ndim):
        raise ValueError(f"seq_dim={seq_dim} is out of range for input with {x.ndim} dims.")
    if x.size(norm_seq_dim) <= 0:
        raise ValueError("Sequence length along seq_dim must be greater than 0.")

    with torch.no_grad():
        sample_token = _slice_token(x, norm_seq_dim, 0, keepdim)

    init_vars_grid, var_zeros = _init_custom_vars(
        x, sample_token, len(layers), layer_vars, init_vars
    )
    stack_flags = _StackFlags(
        forwards=stack_forwards,
        laterals=stack_laterals,
        backwards=stack_backwards,
        zero=torch.zeros((), dtype=x.dtype, device=x.device),
    )

    if max_iters == 1:
        return _run_single_pass(
            layers, x, norm_seq_dim, keepdim,
            init_laterals, init_backwards, init_vars_grid, var_zeros, stack_flags,
        )

    return _run_settling_passes(
        layers, x, norm_seq_dim, keepdim,
        init_laterals, init_backwards, init_vars_grid, var_zeros, stack_flags,
        max_iters, converge_fraction,
    )