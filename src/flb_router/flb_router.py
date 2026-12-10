from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn

from . import _C
from .helpers.compiler import LayerCompiler

VarSpec = Union[int, float, str]


def _validate_var_specs(layer_vars: Optional[Dict[str, VarSpec]]) -> Dict[str, VarSpec]:
    """Validate custom variable defaults declared at router initialization."""
    if layer_vars is None:
        return {}
    if not isinstance(layer_vars, dict):
        raise ValueError("layer_vars must be a dict mapping variable names to defaults.")

    specs: Dict[str, VarSpec] = {}
    for name, spec in layer_vars.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Each key in layer_vars must be a non-empty string.")
        is_scalar = isinstance(spec, (int, float)) and not isinstance(spec, bool)
        if spec != "like_input" and not is_scalar:
            raise ValueError(
                f"Unsupported default for layer_vars['{name}']: {spec!r}. "
                f"Expected a scalar number or 'like_input'."
            )
        specs[name] = spec
    return specs


def _validate_convergence_args(
    max_iters: int,
    converge_fraction: Optional[float],
) -> float:
    """Validate settling arguments and normalize None to 0.0 (halting disabled)."""
    if not isinstance(max_iters, int) or isinstance(max_iters, bool) or max_iters < 1:
        raise ValueError(f"max_iters must be an integer >= 1, got {max_iters!r}.")

    if converge_fraction is None:
        return 0.0
    if isinstance(converge_fraction, bool) or not isinstance(converge_fraction, (int, float)):
        raise ValueError(
            f"converge_fraction must be a float in [0.0, 1.0] or None, got {converge_fraction!r}."
        )

    fraction = float(converge_fraction)
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(
            f"converge_fraction must be in [0.0, 1.0], got {converge_fraction!r}."
        )
    return fraction


class FlbRouter(nn.Module):
    """Wavefront router for Feedforward-Lateral-Backward layers."""

    def __init__(
        self,
        layers: Iterable[nn.Module],
        seq_dim: int = 1,
        keepdim: bool = True,
        layer_vars: Optional[Dict[str, VarSpec]] = None,
        stack_forwards: bool = False,
        stack_laterals: bool = False,
        stack_backwards: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__()
        layer_list = list(layers)
        if not layer_list:
            raise ValueError("FlbRouter requires at least one layer.")

        self._var_specs = _validate_var_specs(layer_vars)
        self.var_names: List[str] = list(self._var_specs.keys())
        self.layers = nn.ModuleList(layer_list)
        self.seq_dim = seq_dim
        self.keepdim = keepdim
        self.stack_forwards = bool(stack_forwards)
        self.stack_laterals = bool(stack_laterals)
        self.stack_backwards = bool(stack_backwards)
        self.debug = debug

        self._compiler = LayerCompiler(debug=debug)
        self._backend = _C.Router(debug)

    def _prep_input(self, x: torch.Tensor) -> Tuple[int, torch.Tensor]:
        if x.ndim < 2:
            raise ValueError(
                f"Expected input with at least 2 dimensions, got shape {tuple(x.shape)}."
            )

        seq_dim = self.seq_dim if self.seq_dim >= 0 else x.ndim + self.seq_dim
        if not (0 <= seq_dim < x.ndim):
            raise ValueError(
                f"seq_dim={self.seq_dim} is out of range for input with {x.ndim} dims."
            )
        if x.size(seq_dim) == 0:
            raise ValueError("Input sequence length along seq_dim must be greater than 0.")

        with torch.no_grad():
            sample_token = x.narrow(seq_dim, 0, 1) if self.keepdim else x.select(seq_dim, 0)

        return seq_dim, sample_token

    def _validate_state_list(
        self,
        state: Optional[Sequence[torch.Tensor]],
        name: str,
    ) -> List[torch.Tensor]:
        if state is None:
            return []

        state_list = list(state)
        if len(state_list) != len(self.layers):
            raise ValueError(
                f"{name} must have length {len(self.layers)}, got {len(state_list)}."
            )
        for idx, item in enumerate(state_list):
            if not isinstance(item, torch.Tensor):
                raise ValueError(
                    f"{name}[{idx}] must be a torch.Tensor, got {type(item).__name__}."
                )
        return state_list

    def _prep_custom_vars(
        self,
        x: torch.Tensor,
        sample_token: torch.Tensor,
        init_vars: Optional[Dict[str, Sequence[torch.Tensor]]],
    ) -> Tuple[List[List[torch.Tensor]], List[torch.Tensor]]:
        if init_vars is not None:
            if not isinstance(init_vars, dict):
                raise ValueError("init_vars must be a dict mapping variable names to layer lists.")
            unknown = set(init_vars.keys()) - set(self._var_specs.keys())
            if unknown:
                raise ValueError(
                    f"Unknown variable names in init_vars: {sorted(unknown)}. "
                    f"Declared layer_vars are: {self.var_names}."
                )

        if not self._var_specs:
            return [], []

        num_layers = len(self.layers)
        init_vars_grid: List[List[torch.Tensor]] = []
        var_zeros: List[torch.Tensor] = []

        for name, spec in self._var_specs.items():
            override = init_vars.get(name) if init_vars is not None else None
            if override is not None:
                row = self._validate_state_list(override, f"init_vars['{name}']")
                zero_tensor = torch.zeros_like(row[0]).detach()
                init_vars_grid.append(row)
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
                init_vars_grid.append([init_tensor] * num_layers)
                var_zeros.append(zero_tensor)

        return init_vars_grid, var_zeros

    def forward(
        self,
        x: torch.Tensor,
        init_laterals: Optional[Sequence[torch.Tensor]] = None,
        init_backwards: Optional[Sequence[torch.Tensor]] = None,
        init_vars: Optional[Dict[str, Sequence[torch.Tensor]]] = None,
        max_iters: int = 1,
        converge_fraction: Optional[float] = 1.0,
    ) -> Tuple[Any, ...]:
        # Both converge_fraction=None and 0.0 disable early halting inside the C++ router.
        fraction = _validate_convergence_args(max_iters, converge_fraction)
        seq_dim, sample_token = self._prep_input(x)

        compiled, recompiled = self._compiler.get_compiled(
            self.layers,
            x.device,
            x.dtype,
            self.training,
        )
        if recompiled:
            self._backend.set_layers([layer._c for layer in compiled])

        laterals_in = self._validate_state_list(init_laterals, "init_laterals")
        backwards_in = self._validate_state_list(init_backwards, "init_backwards")
        vars_in, var_zeros = self._prep_custom_vars(x, sample_token, init_vars)

        # Shared 0D zero tensor used to mask upper slots (j > idx) in stacked stream lists.
        any_stacked = self.stack_forwards or self.stack_laterals or self.stack_backwards
        stack_zero = (
            torch.zeros((), dtype=x.dtype, device=x.device)
            if any_stacked
            else torch.empty(0)
        )

        sequence_out, final_laterals, final_backwards, final_custom = self._backend.forward(
            x,
            seq_dim,
            self.keepdim,
            laterals_in,
            backwards_in,
            vars_in,
            var_zeros,
            max_iters,
            fraction,
            self.stack_forwards,
            self.stack_laterals,
            self.stack_backwards,
            stack_zero,
        )

        return (sequence_out, final_laterals, final_backwards, *final_custom)

    def last_iters(self) -> List[int]:
        return list(self._backend.last_iters())

    def last_ticks(self) -> int:
        return int(self._backend.last_ticks())