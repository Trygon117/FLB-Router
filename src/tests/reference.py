from typing import List, Sequence, Tuple
import torch
import torch.nn as nn


def python_wavefront_forward(layers: Sequence[nn.Module], x: torch.Tensor, seq_dim: int = 1, keepdim: bool = True,) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Pure Python reference implementation of the staggered FLB wavefront loop."""
    if len(layers) == 0:
        raise ValueError("Expected at least one layer.")
    if x.ndim < 2:
        raise ValueError(f"Expected input with at least 2 dimensions, got shape {tuple(x.shape)}.")

    norm_seq_dim = seq_dim if seq_dim >= 0 else x.ndim + seq_dim
    if not (0 <= norm_seq_dim < x.ndim):
        raise ValueError(f"seq_dim={seq_dim} is out of range for input with {x.ndim} dims.")

    seq_len = x.size(norm_seq_dim)
    if seq_len <= 0:
        raise ValueError("Sequence length along seq_dim must be greater than 0.")

    num_layers = len(layers)
    total_ticks = 2 * seq_len + num_layers - 2

    idx_tensors = [torch.tensor(i, dtype=torch.long) for i in range(num_layers)]
    tick_tensors = [torch.tensor(t, dtype=torch.long) for t in range(total_ticks)]

    f_state: List[torch.Tensor | None] = [None] * num_layers
    l_state: List[torch.Tensor | None] = [None] * num_layers
    b_state: List[torch.Tensor | None] = [None] * num_layers
    top_outputs: List[torch.Tensor] = []

    for t in range(total_ticks):
        for i in range(num_layers):
            if t < i or ((t - i) % 2 != 0):
                continue
            s = (t - i) // 2
            if s >= seq_len:
                continue

            if i == 0:
                f_in = x.narrow(norm_seq_dim, s, 1) if keepdim else x.select(norm_seq_dim, s)
            else:
                prev_f = f_state[i - 1]
                assert prev_f is not None
                f_in = prev_f

            if s == 0:
                l_in = torch.zeros_like(f_in)
            else:
                prev_l = l_state[i]
                assert prev_l is not None
                l_in = prev_l

            if i == num_layers - 1 or s == 0:
                b_in = torch.zeros_like(f_in)
            else:
                next_b = b_state[i + 1]
                assert next_b is not None
                b_in = next_b

            f_out, l_out, b_out = layers[i](f_in, l_in, b_in, idx_tensors[i], tick_tensors[t])
            f_state[i] = f_out
            l_state[i] = l_out
            b_state[i] = b_out

            if i == num_layers - 1:
                top_outputs.append(f_out)

    sequence_out = (
        torch.cat(top_outputs, dim=norm_seq_dim)
        if keepdim
        else torch.stack(top_outputs, dim=norm_seq_dim)
    )
    final_laterals = [lat for lat in l_state if lat is not None]
    return sequence_out, final_laterals