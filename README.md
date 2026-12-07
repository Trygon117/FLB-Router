# FlbRouter: C++ / CUDA Wavefront Routing Engine for FLB Architectures
 
FlbRouter is a C++ and CUDA routing engine with a lightweight Python interface and PyTorch JIT compilation. It executes staggered multi-stream wavefront recurrence for Feedforward-Lateral-Backward (FLB) neural network layers.

## V1 Design Outline

| Area | V1 Decision | Reasoning / Notes |
| :--- | :--- | :--- |
| **Core Connections** | Fixed triadic wiring between adjacent layers for forward, lateral, and backward signals | Keeps routing simple and bug-free for V1. No skip connections or custom routing tuples. |
| **Execution Schedule** | Single lockstep staggered wavefront across CUDA streams (`2S + L - 2` ticks) | Preserves causal feedback timing while running independent layers in parallel. Targets known sequences such as training and prefill. |
| **Input Handling** | Sequential token slicing along user-defined `seq_dim` with a `keepdim` flag | Uses zero-copy tensor views on the CPU so layers can receive either `(Batch, 1, Dim)` or `(Batch, Dim)`. |
| **Layer Signature** | Inputs `(forward_in, lateral_in, backward_in, idx, tick)` and outputs `(forward_out, lateral_out, backward_out)` | `idx` and `tick` are passed as 0D integer tensors so users do not need type hints, keeping the signature ready for future features. |
| **Compilation** | Lazy compilation on the first forward pass via `torch.jit.script` (with `trace` fallback) | Keeps `.to(device)` flexible and preserves Python `if` statements. Compilation logic lives in a separate helper module. |
| **Halting Rule** | None in V1 | Wavefront runs for the full input sequence. Early stopping is deferred to future work. |
| **Extra Variables** | None in V1 | Layers only exchange forward, lateral, and backward tensors. Custom variable passing and in-loop auxiliary losses are deferred to future work. |
| **Router Outputs** | Returns `(sequence_out, final_laterals)` | Collects every top-layer forward output across the wavefront along with each layer's final lateral state. |
| **Memory & Backprop** | User calls `.detach()` inside layers if needed | PyTorch Autograd handles full BPTT across our CUDA streams automatically using GPU wait events when gradients are not detached. |
| **Debugging** | Built-in `debug=True` flag in the C++ backend | Logs tick numbers and active layers directly to the console without interfering with JIT compilation. |
| **Future Work** | Early halting, custom variables, autoregressive single-token inference | Deferred until V1 is tested and benchmarked. |
 
## Build Instructions

Ensure your Conda environment is active with PyTorch, numpy, and ninja installed, then install the package in editable mode with the C++ extension compiled:

```bash
conda activate gridroute
pip install --no-build-isolation -e .
```

## Run Instructions & Testing

To verify the build and run the test suite (comparing the routing engine against a pure Python sequential baseline), execute:

```bash
PYTHONPATH=. pytest -v
```

 ## Code Layout
* README.md - Project overview, build/run instructions, and code organization guide.
* AI_USAGE.md - Required disclosure log of AI tooling, generated components, and verification methods.
* setup.py - Build configuration script compiling the C++/CUDA extension (`flb_router._C`) via PyTorch `cpp_extension`.
* requirements.txt - Python package dependencies for the Conda environment.
* src/ - Main Python package directory.
    * __init__.py - Exposes `FlbRouter`.
    * flb_router.py - Main PyTorch module interface, lazy compilation trigger, and Python reference wavefront loop.
    * helpers/ - Compilation utilities for `torch.jit.script` and fallback handling.
 * csrc/ - C++ backend source directory.
    * router.h & router.cpp - C++ multi-stream CUDA wavefront execution engine.
    * bindings.cpp - Pybind11 bridge exposing C++ classes to Python.
 * tests/ - Test suite directory.
    * Unit and parity tests comparing the C++/CUDA wavefront against a pure Python baseline.