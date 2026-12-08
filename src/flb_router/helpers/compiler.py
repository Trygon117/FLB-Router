from typing import Dict, List, Optional, Tuple
import warnings
import torch
import torch.nn as nn


class LayerCompiler:
    """Lazily compiles FLB layers with torch.jit.script and a trace fallback."""

    def __init__(self, debug: bool = False) -> None:
        self.debug = debug
        self._compiled: List[torch.jit.ScriptModule] = []
        self._device: Optional[torch.device] = None
        self._dtype: Optional[torch.dtype] = None
        self._training: Optional[bool] = None
        self._used_trace: bool = False

    def get_compiled(self, layers: nn.ModuleList, sample_token: torch.Tensor, is_training: bool,) -> Tuple[List[torch.jit.ScriptModule], bool]:
        needs_recompile = (
            len(self._compiled) != len(layers)
            or self._device != sample_token.device
            or self._dtype != sample_token.dtype
            or (self._used_trace and self._training != is_training)
        )

        if needs_recompile:
            self._compile_all(layers, sample_token, is_training)
        elif self._training != is_training:
            for mod in set(self._compiled):
                mod.train(is_training)
            self._training = is_training

        return self._compiled, needs_recompile

    def _compile_all(self, layers: nn.ModuleList, sample_token: torch.Tensor, is_training: bool,) -> None:
        cache: Dict[int, torch.jit.ScriptModule] = {}
        compiled_list: List[torch.jit.ScriptModule] = []
        used_trace = False
        sample_inputs = None

        for i, mod in enumerate(layers):
            mod_id = id(mod)
            if mod_id in cache:
                compiled_list.append(cache[mod_id])
                continue

            mod.train(is_training)
            compiled_mod = None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    compiled_mod = torch.jit.script(mod)
                    if self.debug:
                        print(f"[LayerCompiler] Layer {i} compiled with torch.jit.script")
                except Exception as err:
                    if sample_inputs is None:
                        zero_state = torch.zeros_like(sample_token)
                        idx_t = torch.tensor(0, dtype=torch.long)
                        tick_t = torch.tensor(0, dtype=torch.long)
                        sample_inputs = (zero_state, zero_state, zero_state, idx_t, tick_t)

                    compiled_mod = torch.jit.trace(mod, sample_inputs, check_trace=False)
                    used_trace = True
                    if self.debug:
                        print(
                            f"[LayerCompiler] Layer {i} fell back to torch.jit.trace "
                            f"(script error: {err})"
                        )

            compiled_mod.train(is_training)
            cache[mod_id] = compiled_mod
            compiled_list.append(compiled_mod)

        self._compiled = compiled_list
        self._device = sample_token.device
        self._dtype = sample_token.dtype
        self._training = is_training
        self._used_trace = used_trace