from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union
import warnings
import torch
import torch.nn as nn

RouteItem = Union[str, int, Tuple[int, str], Tuple[int, int, str]]
LayerDef = Tuple[nn.Module, List[RouteItem]]
CheckDef = Tuple[nn.Module, Union[List[str], Tuple[str, ...]], List[RouteItem]]
VarDef = Union[str, Tuple[str, str]]


@dataclass
class RouteSpec:
    target_layer: Optional[int]
    rank: Optional[int]
    var_name: Optional[str]


class FlbRouter(nn.Module):
    def __init__(
        self,
        layers: List[LayerDef],
        check_module: Optional[CheckDef] = None,
        variables: Optional[List[VarDef]] = None,
        schedule: str = "wavefront",
        auto_index_vars: bool = True,
        detach_between_ticks: bool = True,
        debug: bool = False,
    ) -> None:
        super().__init__()
        if len(layers) == 0:
            raise ValueError("FlbRouter requires at least one layer definition.")

        self.num_layers = len(layers)
        self.schedule = schedule.lower()
        self.auto_index_vars = auto_index_vars
        self.detach_between_ticks = detach_between_ticks
        self.debug = debug

        # Parse variable update rules (default to overwrite)
        self.var_rules: Dict[str, str] = {}
        if variables is not None:
            for item in variables:
                if isinstance(item, str):
                    self.var_rules[item] = "overwrite"
                elif isinstance(item, (tuple, list)):
                    self.var_rules[str(item[0])] = str(item[1]).lower()

        self.layer_modules = nn.ModuleList([mod for mod, _ in layers])
        self.raw_layer_routes = [routes for _, routes in layers]

        self.check_mod: Optional[nn.Module] = None
        self.check_in_vars: List[str] = []
        self.raw_check_routes: List[RouteItem] = []

        if check_module is not None:
            self.check_mod = check_module[0]
            self.check_in_vars = list(check_module[1])
            self.raw_check_routes = list(check_module[2])

        self.layer_routes: List[List[RouteSpec]] = []
        self.check_routes: List[RouteSpec] = []
        self.expected_ranks: List[List[int]] = []
        self.waves: List[List[int]] = []

        self._build_routing_table()
        self._build_schedule_waves()

        self._is_compiled = False
        self.compiled_layers: List[torch.jit.ScriptModule] = []
        self.compiled_check: Optional[torch.jit.ScriptModule] = []

    def _build_routing_table(self) -> None:
        var_counts: Dict[str, int] = {}
        if self.auto_index_vars:
            for routes in self.raw_layer_routes:
                for item in routes:
                    v_name = self._extract_var_name(item)
                    if v_name is not None:
                        var_counts[v_name] = var_counts.get(v_name, 0) + 1

        rank_sets: List[Set[int]] = [set() for _ in range(self.num_layers)]
        rank_sets[0].add(0)

        for i, routes in enumerate(self.raw_layer_routes):
            parsed_list: List[RouteSpec] = []
            for out_idx, item in enumerate(routes):
                spec = self._parse_route_item(item, source_idx=i, out_idx=out_idx, var_counts=var_counts)
                if spec.target_layer is not None and 0 <= spec.target_layer < self.num_layers and spec.rank is not None:
                    rank_sets[spec.target_layer].add(spec.rank)
                parsed_list.append(spec)
            self.layer_routes.append(parsed_list)

        if self.check_mod is not None:
            for out_idx, item in enumerate(self.raw_check_routes):
                spec = self._parse_route_item(item, source_idx=self.num_layers, out_idx=out_idx, var_counts=var_counts)
                if spec.target_layer is not None and 0 <= spec.target_layer < self.num_layers and spec.rank is not None:
                    rank_sets[spec.target_layer].add(spec.rank)
                self.check_routes.append(spec)

        self.expected_ranks = [sorted(list(r_set)) for r_set in rank_sets]

    def _extract_var_name(self, item: RouteItem) -> Optional[str]:
        if isinstance(item, str):
            return item
        if isinstance(item, (tuple, list)):
            for element in item:
                if isinstance(element, str):
                    return element
        return None

    def _parse_route_item(self, item: RouteItem, source_idx: int, out_idx: int, var_counts: Dict[str, int]) -> RouteSpec:
        # Default target offsets based on standard FLB output positions if not explicitly given
        # Output 0: Forward (+1, rank 0)
        # Output 1: Lateral (0, rank 1)
        # Output 2: Backward (-1, rank 2)
        default_offsets = {0: (+1, 0), 1: (0, 1), 2: (-1, 2)}

        if isinstance(item, str):
            # Pure variable output (like "aux")
            v_name = item
            if self.auto_index_vars and var_counts.get(v_name, 0) > 1 and source_idx < self.num_layers:
                v_name = f"{item}_{source_idx}"
            return RouteSpec(target_layer=None, rank=None, var_name=v_name)

        if isinstance(item, int):
            # Just an offset number (e.g. +1)
            offset = int(item)
            default_rank = default_offsets.get(out_idx, (0, out_idx))[1]
            return RouteSpec(target_layer=source_idx + offset, rank=default_rank, var_name=None)

        if isinstance(item, (tuple, list)):
            if len(item) == 2 and isinstance(item[1], str):
                # e.g., (0, "b") -> offset=0, var_name="b", rank inferred from out_idx
                offset = int(item[0])
                raw_var = str(item[1])
                default_rank = default_offsets.get(out_idx, (0, out_idx))[1]
                v_name = f"{raw_var}_{source_idx}" if (self.auto_index_vars and var_counts.get(raw_var, 0) > 1 and source_idx < self.num_layers) else raw_var
                return RouteSpec(target_layer=source_idx + offset, rank=default_rank, var_name=v_name)

            if len(item) >= 2:
                # e.g., (0, 1, "b") or (+1, 0, "x_out")
                offset, rank = int(item[0]), int(item[1])
                v_name = None
                if len(item) == 3 and item[2] is not None:
                    raw_var = str(item[2])
                    v_name = f"{raw_var}_{source_idx}" if (self.auto_index_vars and var_counts.get(raw_var, 0) > 1 and source_idx < self.num_layers) else raw_var
                return RouteSpec(target_layer=source_idx + offset, rank=rank, var_name=v_name)

        raise TypeError(f"Unsupported route definition: {item}")

    def _build_schedule_waves(self) -> None:
        if self.schedule == "sequential":
            self.waves = [[i] for i in range(self.num_layers)]
        elif self.schedule == "wavefront":
            evens = [i for i in range(0, self.num_layers, 2)]
            odds = [i for i in range(1, self.num_layers, 2)]
            self.waves = [w for w in (evens, odds) if len(w) > 0]
        elif self.schedule == "jacobi":
            self.waves = [list(range(self.num_layers))]
        else:
            raise ValueError(f"Unknown schedule '{self.schedule}'.")

    def _trace_or_script(self, mod: nn.Module, sample_inputs: Tuple[torch.Tensor, ...], cache: Dict[int, torch.jit.ScriptModule]) -> torch.jit.ScriptModule:
        mod_id = id(mod)
        if mod_id not in cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    compiled = torch.jit.trace(mod, sample_inputs, check_trace=False)
                except Exception:
                    compiled = torch.jit.script(mod)
            cache[mod_id] = compiled
        return cache[mod_id]

    def _update_variable(self, var_table: Dict[str, torch.Tensor], name: str, val: torch.Tensor) -> None:
        rule = self.var_rules.get(name, "overwrite")
        if name not in var_table:
            var_table[name] = val
            return

        if rule == "sum":
            var_table[name] = var_table[name] + val
        elif rule == "product":
            var_table[name] = var_table[name] * val
        elif rule in ("div", "division"):
            var_table[name] = var_table[name] / val
        elif rule == "sub":
            var_table[name] = var_table[name] - val
        else:
            var_table[name] = val

    def forward(
        self,
        x: torch.Tensor,
        max_steps: int = 12,
        init_vars: Optional[Dict[str, torch.Tensor]] = None,
        return_vars: Optional[Union[str, List[str]]] = None,
    ) -> Dict[str, torch.Tensor]:
        layer_inputs: List[Dict[int, torch.Tensor]] = []
        for i in range(self.num_layers):
            ranks = self.expected_ranks[i]
            port_map = {r: torch.zeros_like(x) for r in ranks}
            if i == 0 and len(ranks) > 0:
                port_map[ranks[0]] = x
            layer_inputs.append(port_map)

        var_table: Dict[str, torch.Tensor] = {}
        if init_vars is not None:
            var_table.update(init_vars)

        if not self._is_compiled:
            self._lazy_compile(layer_inputs, var_table)

        var_table = self._run_python_loop(layer_inputs, var_table, max_steps)

        # Assemble final output dictionary, applying "index" stacking rules where requested
        final_outputs: Dict[str, torch.Tensor] = {}
        # Find base variable names that use the "index" rule
        indexed_vars = {k for k, rule in self.var_rules.items() if rule == "index"}

        all_keys = set(var_table.keys())
        for base_v in indexed_vars:
            per_layer_tensors = [var_table[f"{base_v}_{i}"] for i in range(self.num_layers) if f"{base_v}_{i}" in var_table]
            if per_layer_tensors:
                final_outputs[base_v] = torch.stack(per_layer_tensors, dim=0)

        for k, v in var_table.items():
            # Skip unindexed raw per-layer keys if their base variable is indexed
            base_name = k.rsplit("_", 1)[0]
            if base_name in indexed_vars and k.split("_")[-1].isdigit():
                continue
            final_outputs[k] = v

        if return_vars is None:
            return final_outputs
        if isinstance(return_vars, str):
            return {return_vars: final_outputs[return_vars]}
        return {name: final_outputs[name] for name in return_vars}

    def _lazy_compile(self, layer_inputs: List[Dict[int, torch.Tensor]], var_table: Dict[str, torch.Tensor]) -> None:
        mod_cache: Dict[int, torch.jit.ScriptModule] = {}
        self.compiled_layers.clear()

        temp_inputs = [{r: t.detach().clone() for r, t in pmap.items()} for pmap in layer_inputs]
        temp_vars = {k: v.detach().clone() for k, v in var_table.items()}

        with torch.no_grad():
            for i in range(self.num_layers):
                ordered_args = tuple(temp_inputs[i][r] for r in self.expected_ranks[i])
                compiled_mod = self._trace_or_script(self.layer_modules[i], ordered_args, mod_cache)
                self.compiled_layers.append(compiled_mod)

                raw_out = compiled_mod(*ordered_args)
                out_tuple = raw_out if isinstance(raw_out, (tuple, list)) else (raw_out,)
                for val, spec in zip(out_tuple, self.layer_routes[i]):
                    if spec.var_name is not None:
                        self._update_variable(temp_vars, spec.var_name, val)
                    if spec.target_layer is not None and 0 <= spec.target_layer < self.num_layers and spec.rank is not None:
                        temp_inputs[spec.target_layer][spec.rank] = val.detach()

            if self.check_mod is not None:
                # Prepare check module inputs, supporting indexed stacking on the fly if requested
                check_args = []
                for name in self.check_in_vars:
                    if name in temp_vars:
                        check_args.append(temp_vars[name])
                    elif self.var_rules.get(name) == "index":
                        layer_tensors = [temp_vars[f"{name}_{i}"] for i in range(self.num_layers) if f"{name}_{i}" in temp_vars]
                        check_args.append(torch.stack(layer_tensors, dim=0))
                    else:
                        raise KeyError(f"Check module requested variable '{name}', but it was not found.")
                self.compiled_check = self._trace_or_script(self.check_mod, tuple(check_args), mod_cache)

        self._is_compiled = True

    def _run_python_loop(self, layer_inputs: List[Dict[int, torch.Tensor]], var_table: Dict[str, torch.Tensor], max_steps: int) -> Dict[str, torch.Tensor]:
        for tick in range(max_steps):
            for wave_idx, wave in enumerate(self.waves):
                staged_updates: List[Tuple[int, int, torch.Tensor]] = []

                for layer_idx in wave:
                    ranks = self.expected_ranks[layer_idx]
                    in_args = [layer_inputs[layer_idx][r] for r in ranks]
                    raw_out = self.compiled_layers[layer_idx](*in_args)
                    out_tuple = raw_out if isinstance(raw_out, (tuple, list)) else (raw_out,)

                    for val, spec in zip(out_tuple, self.layer_routes[layer_idx]):
                        if spec.var_name is not None:
                            self._update_variable(var_table, spec.var_name, val)
                        if spec.target_layer is not None and spec.rank is not None:
                            routed_val = val.detach() if self.detach_between_ticks else val
                            staged_updates.append((spec.target_layer, spec.rank, routed_val))

                for target_layer, rank, val in staged_updates:
                    layer_inputs[target_layer][rank] = val

            if self.compiled_check is not None:
                check_args = []
                for name in self.check_in_vars:
                    if name in var_table:
                        check_args.append(var_table[name])
                    elif self.var_rules.get(name) == "index":
                        layer_tensors = [var_table[f"{name}_{i}"] for i in range(self.num_layers) if f"{name}_{i}" in var_table]
                        check_args.append(torch.stack(layer_tensors, dim=0))
                    else:
                        raise KeyError(f"Check module requested variable '{name}', but it was not found.")

                check_out = self.compiled_check(*check_args)
                check_tuple = check_out if isinstance(check_out, (tuple, list)) else (check_out,)

                should_halt = bool(check_tuple[0].item())
                remaining_outs = check_tuple[1:]

                for val, spec in zip(remaining_outs, self.check_routes):
                    if spec.var_name is not None:
                        self._update_variable(var_table, spec.var_name, val)
                    if spec.target_layer is not None and spec.rank is not None:
                        routed_val = val.detach() if self.detach_between_ticks else val
                        layer_inputs[spec.target_layer][spec.rank] = routed_val

                if self.debug:
                    print(f"[Tick {tick} | Check] should_halt={should_halt}")

                if should_halt:
                    break

        return var_table