# FLB-Router: C++ / CUDA Wavefront Routing Engine for FLB Architectures
 
FLB-Router is a C++ and CUDA routing engine with a lightweight Python interface and PyTorch JIT compilation. It executes staggered multi-stream wavefront recurrence for Feedforward-Lateral-Backward (FLB) neural network layers.

## V1 Frontend & API Design

| Area | V1 Decision | Reasoning / Notes | Location |
| :--- | :--- | :--- | :--- |
| **Core Connections** | Fixed triadic wiring between adjacent layers for forward, lateral, and backward signals | Keeps routing simple and bug-free while still supporting heterogeneous layers, such as different widths or a custom decoder head at the top. No skip connections or custom routing tuples in V1. | `src/flb_router/`, `src/backend/router.cpp` |
| **Input Handling** | Sequential token slicing along a user-defined `seq_dim` with a `keepdim` flag | Uses zero-copy tensor views on CPU or GPU so layers can handle any tensor rank, from 3D sequences to 4D patch grids like `(Batch, Steps, Patches, Dim)`. | `src/flb_router/`, `src/backend/router.cpp` |
| **Layer Signature** | Inputs `(forward_in, lateral_in, backward_in, idx, tick)` and outputs `(forward_out, lateral_out, backward_out)` | Passes `idx` and `tick` as 0D integer tensors so users do not need TorchScript type hints, keeping the interface ready for future features. | `src/flb_router/`, `src/backend/router.cpp` |
| **Compilation** | Lazy compilation on the first forward pass via `torch.jit.script` with a `trace` fallback | Keeps `.to(device)` flexible and preserves Python `if` statements inside layers. Compilation logic lives in a dedicated `LayerCompiler` helper. | `src/flb_router/` |
| **Router Outputs** | Returns `(sequence_out, final_laterals)` | Collects every top-layer forward output across the wavefront along with each layer's final lateral state. | `src/backend/router.cpp` |
| **Halting Rule** | None in V1 | The wavefront runs for the full input sequence. Full-stack early halting with a user-defined convergence check is deferred to V2. | Planned for V2 |
| **Extra Variables** | None in V1 | Layers only exchange forward, lateral, and backward tensors. Custom state variables and in-loop auxiliary losses are deferred to V2. | Planned for V2 |
| **Future Work** | Early halting, custom state variables, and autoregressive single-token inference | Deferred to V2 now that V1 parity testing and benchmarking are complete. | Planned for V2 |

## V1 Backend Design

| Area | V1 Decision | Reasoning / Notes | Location |
| :--- | :--- | :--- | :--- |
| **Modular Architecture** | Split C++ code into separate modules for threading, CUDA context, routing, and Python bindings | Moves all `#ifdef WITH_CUDA` stream and event plumbing out of the scheduler so each file stays short and focused on one job. | `src/backend/` (`thread_pool.h`, `cuda_context.h/.cpp`, `router.h/.cpp`, `bindings.cpp`) |
| **GIL Release** | Releases Python's Global Interpreter Lock when entering C++ `forward()` | Lets background C++ threads dispatch compiled `torch::jit::Module` layers across multiple CPU cores at the same time without stalling on Python. | `src/backend/bindings.cpp` |
| **Wavefront Scheduling** | Barrier-free dependency graph (DAG) driven by atomic counters per `(layer, token)` node | Finishing a layer unlocks its two downstream neighbors right away instead of waiting at a CPU barrier every tick. Logical ticks (`t = i + 2s`) still preserve causal feedback timing. | `src/backend/router.cpp` |
| **Paired CUDA Streams** | `ceil(L / 2)` persistent non-blocking CUDA streams shared by adjacent layer pairs `(2k, 2k + 1)` | Cuts stream overhead in half while still letting every active layer in a wave execute concurrently on the GPU. | `src/backend/cuda_context.h/.cpp` |
| **Stream-Pinned Thread Pool** | Persistent pool of `min(ceil(L / 2), hardware_concurrency)` workers with one private queue per thread | Pinning Worker `k` strictly to Stream `k` stops threads from creating duplicate 8.125 MB cuBLAS workspaces across streams, avoiding over 550 MB of workspace buildup in benchmarks. | `src/backend/thread_pool.h`, `src/backend/router.cpp` |
| **Cross-Stream Sync & Safety** | Stack-allocated `LayerGuard` binds device and stream, waits on neighbor events, and calls `record_stream` | Keeps background worker threads bound to the right GPU and stops PyTorch's allocator from reusing tensors before another stream finishes reading them. | `src/backend/cuda_context.h/.cpp` |
| **Thread-Local Modes & Fallbacks** | Workers inherit caller `GradMode` and `InferenceMode`, forward exceptions, and fall back to serial dispatch for shared weights | Makes `torch.no_grad()` and error handling work normally across threads while preventing race conditions if multiple depths share one module pointer. | `src/backend/router.cpp`, `src/backend/thread_pool.h` |
| **Memory & Backprop** | Automatic PyTorch Autograd across streams, with user-controlled `.detach()` inside layers | PyTorch runs backward ops on the same CUDA streams used in forward, enabling real backward overlap on large workloads. Uses more peak VRAM than `torch.compile` (about 37% more on `xlarge_8L`) because TorchScript keeps unfused activations alive and cross-stream buffers stay pinned longer. | `src/backend/cuda_context.cpp`, `src/backend/router.cpp` |
| **Resource Caching** | Pre-allocated 0D `idx` and `tick` tensors alongside persistent CUDA streams and events | Reuses setup objects across batches so repeated forward passes avoid extra allocation overhead. | `src/backend/router.cpp`, `src/backend/cuda_context.cpp` |
| **Debugging** | Built-in `debug=True` flag protected by a mutex in C++ | Logs each `(tick, layer, step)` cleanly as worker threads run without interfering with JIT compilation or scrambling console output. | `src/backend/router.h/.cpp` |
 
## Build Instructions

Ensure your Conda environment is active with PyTorch, numpy, and ninja installed, then install the package in editable mode with the C++ extension compiled:

```bash
conda activate FLB-Router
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
* src/
   * flb_router/ - Main Python package directory.
      * __init__.py - Exposes `FlbRouter`.
      * flb_router.py - Main PyTorch module interface, lazy compilation trigger, and Python reference wavefront loop.
      * helpers/ - Compilation utilities for `torch.jit.script` and fallback handling.
         * __init__.py - Exposes `FlbRouter/helpers`.
   * backend/ - C++ backend source directory.
      * router.h & router.cpp - C++ multi-stream CUDA wavefront execution engine.
      * bindings.cpp - Pybind11 bridge exposing C++ classes to Python.
   * tests/ - Test suite directory.
      * Unit and parity tests comparing the C++/CUDA wavefront against a pure Python baseline.