from typing import Dict, List, Optional, Tuple
import warnings
import torch
import torch.nn as nn


class LayerCompiler:
    """Lazily compiles FLB layers with torch.jit.script."""

    def __init__(self, debug: bool = False) -> None:
        self.debug = debug
        self._compiled: List[torch.jit.ScriptModule] = []
        self._layer_ids: Tuple[int, ...] = ()
        self._device: Optional[torch.device] = None
        self._dtype: Optional[torch.dtype] = None
        self._training: Optional[bool] = None

    def get_compiled(
        self,
        layers: nn.ModuleList,
        device: torch.device,
        dtype: torch.dtype,
        is_training: bool,
    ) -> Tuple[List[torch.jit.ScriptModule], bool]:
        layer_ids = tuple(id(layer) for layer in layers)
        needs_recompile = (
            self._layer_ids != layer_ids
            or self._device != device
            or self._dtype != dtype
        )

        if needs_recompile:
            self._compile_all(layers, layer_ids, device, dtype, is_training)
        elif self._training != is_training:
            for compiled_layer in set(self._compiled):
                compiled_layer.train(is_training)
            self._training = is_training

        return self._compiled, needs_recompile

    def _compile_all(
        self,
        layers: nn.ModuleList,
        layer_ids: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        is_training: bool,
    ) -> None:
        # Deduplicate by Python object id so shared-weight layers compile once
        # and keep the same underlying TorchScript module pointer.
        compiled_by_id: Dict[int, torch.jit.ScriptModule] = {}
        compiled_list: List[torch.jit.ScriptModule] = []

        for layer_idx, layer in enumerate(layers):
            layer_id = layer_ids[layer_idx]
            if layer_id in compiled_by_id:
                compiled_list.append(compiled_by_id[layer_id])
                continue

            layer.train(is_training)
            try:
                # TorchScript emits a FutureWarning on recent PyTorch versions even
                # though it is required here for GIL-free C++ layer dispatch.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r".*torch\.jit\.script.*deprecated.*",
                        category=FutureWarning,
                    )
                    compiled_layer = torch.jit.script(layer)
                if self.debug:
                    print(f"[LayerCompiler] Layer {layer_idx} compiled with torch.jit.script")
            except Exception as err:
                raise RuntimeError(
                    f"Failed to compile layer {layer_idx} with torch.jit.script. "
                    f"Ensure forward() includes type hints for idx: int, tick: int, "
                    f"and any List[torch.Tensor] stacked streams or custom variables. "
                    f"Original error: {err}"
                ) from err

            compiled_layer.train(is_training)
            compiled_by_id[layer_id] = compiled_layer
            compiled_list.append(compiled_layer)

        self._compiled = compiled_list
        self._layer_ids = layer_ids
        self._device = device
        self._dtype = dtype
        self._training = is_training