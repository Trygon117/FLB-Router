from typing import Iterable, List, Tuple
import torch
import torch.nn as nn

from . import _C
from .helpers.compiler import LayerCompiler

class FlbRouter(nn.Module):
    """V1 staggered wavefront router for Feedforward-Lateral-Backward layers."""

    def __init__(self, layers: Iterable[nn.Module], seq_dim: int = 1, keepdim: bool = True, debug: bool = False,) -> None:
        super().__init__()
        layer_list = list(layers)
        if len(layer_list) == 0:
            raise ValueError("FlbRouter requires at least one layer.")

        self.layers = nn.ModuleList(layer_list)
        self.seq_dim = seq_dim
        self.keepdim = keepdim
        self.debug = debug

        self._compiler = LayerCompiler(debug=debug)
        self._backend = _C.Router(debug)

    def _prep_input(self, x: torch.Tensor) -> Tuple[int, torch.Tensor]:
        if x.ndim < 2:
            raise ValueError(f"Expected input with at least 2 dimensions, got shape {tuple(x.shape)}.")

        seq_dim = self.seq_dim if self.seq_dim >= 0 else x.ndim + self.seq_dim
        if not (0 <= seq_dim < x.ndim):
            raise ValueError(f"seq_dim={self.seq_dim} is out of range for input with {x.ndim} dims.")
        if x.size(seq_dim) == 0:
            raise ValueError("Input sequence length along seq_dim must be greater than 0.")

        with torch.no_grad():
            if self.keepdim:
                sample_token = x.narrow(seq_dim, 0, 1)
            else:
                sample_token = x.select(seq_dim, 0)

        return seq_dim, sample_token

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        seq_dim, sample_token = self._prep_input(x)
        compiled, recompiled = self._compiler.get_compiled(
            self.layers,
            sample_token,
            self.training,
        )

        if recompiled:
            self._backend.set_layers([module._c for module in compiled])

        return self._backend.forward(x, seq_dim, self.keepdim)