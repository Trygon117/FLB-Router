# FLB-Router

FLB-Router is a C++ and CUDA routing engine with a lightweight Python interface and PyTorch JIT compilation. It runs staggered multi-stream wavefront recurrence for Feedforward-Lateral-Backward (FLB) neural network layers.

## Usage & API Reference
## Usage & API Reference

### 1. Quick Start

Define a TorchScript-compatible layer that takes forward, lateral, and backward inputs along with `idx` and `tick`, then wrap a list of layers in `FlbRouter`.

```python
import torch
import torch.nn as nn
from flb_router import FlbRouter


class SimpleFLBBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ff = nn.Linear(dim, dim)
        self.lat = nn.Linear(dim, dim, bias=False)
        self.fb = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        fwd: torch.Tensor,
        lat: torch.Tensor,
        bwd: torch.Tensor,
        idx: int,
        tick: int,
    ):
        hidden = torch.tanh(self.ff(fwd) + self.lat(lat) + self.fb(bwd))
        return hidden, 0.5 * hidden, 0.25 * hidden


layers = [SimpleFLBBlock(64) for _ in range(4)]
router = FlbRouter(layers, seq_dim=1, keepdim=True)

x = torch.randn(2, 8, 64)
sequence_out, final_laterals, final_backwards = router(x)
```

### 2. Layer Interface

Every layer passed into `FlbRouter` is lazily compiled with `torch.jit.script`, so its `forward` method must include Python type hints for `idx: int`, `tick: int`, and any `List[torch.Tensor]` stacked streams or custom variables.

* **Inputs** `(forward_in, lateral_in, backward_in, idx, tick, *custom_vars)`
  * `forward_in`, `lateral_in`, and `backward_in` are single `torch.Tensor` values by default. Enabling `stack_forwards`, `stack_laterals`, or `stack_backwards` replaces that stream with a `List[torch.Tensor]` of length `L` where slot `idx` holds the layer's direct incoming signal, lower slots expose upward reads, and slots above `idx` are zeroed out.
  * `idx` is the zero-based layer depth and `tick` is the logical wavefront step (`idx + 2 * pass_idx`).
  * `*custom_vars` appends one `List[torch.Tensor]` of length `L` for each key declared in `layer_vars` (in the same order). Lower slots (`j < idx`) hold current-pass outputs from earlier layers, slot `idx` holds this layer's previous value, and upper slots (`j > idx`) are zeroed out.
* **Outputs** `(forward_out, lateral_out, backward_out, [converged], *custom_vars)`
  * Return a tuple starting with the three standard streams.
  * When running settling mode (`max_iters > 1`), include a single-element (0D) boolean `converged` tensor right after `backward_out`. A layer that returns `converged` can also be called with `max_iters=1` without changing its code (the flag is ignored in single-pass mode).
  * Append one updated tensor for each variable declared in `layer_vars`.

### 3. Router Setup (`FlbRouter`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `layers` | Required | Non-empty iterable of `nn.Module` layers ordered from bottom (`idx=0`) to top (`idx=L-1`). Layers can have different widths or share weights. |
| `seq_dim` | `1` | Tensor dimension to slice sequentially across steps. Negative indices are supported. |
| `keepdim` | `True` | When `True`, slices tokens with `narrow` (keeping a size-1 sequence axis) and combines outputs with `torch.cat`. When `False`, slices with `select` and combines with `torch.stack`. |
| `layer_vars` | `None` | Optional dict declaring custom per-layer state variables. Values can be a scalar number (like `0` or `1.0`) or `"like_input"` to match a single sliced token. |
| `stack_forwards` | `False` | Passes `forward_in` as a length `L` list where slot `0` is the raw input, slots `1..idx` are lower layer forward outputs from the current pass, and upper slots are zeroed. |
| `stack_laterals` | `False` | Passes `lateral_in` as a length `L` list where slots below `idx` hold current-pass lower laterals, slot `idx` holds this layer's previous lateral, and upper slots are zeroed. |
| `stack_backwards` | `False` | Passes `backward_in` as a length `L` list where slots below `idx - 1` hold current-pass lower backwards, slot `idx - 1` holds this layer's previous backward, slot `idx` holds feedback from `idx + 1`, and upper slots are zeroed. |
| `debug` | `False` | Prints thread-safe `(tick, layer, step)` or `(token, tick, layer, iter)` traces from C++ and logs JIT compilation messages. |

### 4. Forward Call (`router(...)`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `x` | Required | Input tensor with at least 2 dimensions and a non-zero length along `seq_dim`. |
| `init_laterals` | `None` | Optional length `L` sequence of starting lateral tensors (used for chunked training or single-token stepping). Defaults to zeros matching each layer's input. |
| `init_backwards` | `None` | Optional length `L` sequence of starting backward tensors. Defaults to zeros. |
| `init_vars` | `None` | Optional dict mapping declared `layer_vars` names to length `L` tensor lists to resume custom state across calls. |
| `max_iters` | `1` | Maximum settling passes per input step. Use `1` for normal sequential wavefront execution, or `> 1` to settle each input step iteratively. |
| `converge_fraction` | `1.0` | Fraction of layers in `[0.0, 1.0]` that must report `converged=True` to halt early when `max_iters > 1`. Passing `None` or `0.0` disables early halting and always runs all `max_iters` passes. |

### 5. Outputs & Helpers

Calling `router(...)` always returns a tuple `(sequence_out, final_laterals, final_backwards, *final_custom_vars)`.

* **`sequence_out`** Top-layer forward outputs combined across all input steps along `seq_dim`.
* **`final_laterals`** Length `L` list containing each layer's lateral state after the final step (or final settled pass).
* **`final_backwards`** Length `L` list containing each layer's backward state after the final step.
* **`*final_custom_vars`** One length `L` list per key declared in `layer_vars`, returned in the same order they were declared.
* **`router.last_iters()`** Returns a `List[int]` showing how many iterations ran for each input step during the previous forward call.
* **`router.last_ticks()`** Returns an `int` giving the total number of logical wavefront ticks executed in the previous forward call.



## V2 Frontend & API Design

| Area | V2 Decision | Reasoning / Notes | Location |
| :--- | :--- | :--- | :--- |
| **Core Connections** | Fixed triadic wiring between adjacent layers plus optional destination-indexed stacked streams (`stack_forwards`, `stack_laterals`, `stack_backwards`) | Keeps default routing simple while allowing upward skip connections and heterogeneous stacks like an encoder with a `MultiscaleDecoder` head. Turning a flag on replaces that input with a length `L` list where slot `idx` holds the layer's direct incoming signal and slots above `idx` are zeroed out. | `src/flb_router/flb_router.py`, `src/backend/pass_state.h` |
| **Input Handling** | Sequential token slicing along a user-defined `seq_dim` with a `keepdim` flag, plus state resumption via `init_laterals`, `init_backwards`, and `init_vars` | Uses zero-copy tensor views on CPU or GPU for any tensor rank (from 3D sequences to 4D patch grids like `(Batch, Steps, Patches, Dim)`), enabling chunked training and single-token autoregressive stepping. | `src/flb_router/flb_router.py`, `src/backend/router.cpp` |
| **Layer Signature** | Inputs `(forward_in, lateral_in, backward_in, idx, tick, *custom_vars)` and outputs `(forward_out, lateral_out, backward_out, [converged], *custom_vars)` | Passes `idx` and `tick` as plain Python `int` values instead of 0D tensors so layers can branch and index lists natively in TorchScript without tensor conversion overhead. | `src/flb_router/flb_router.py`, `src/backend/pass_state.h` |
| **Compilation** | Lazy compilation on the first forward pass via `torch.jit.script` only (the V1 `trace` fallback was removed), cached by `(layer IDs, device, dtype, training)` with shared-module deduplication | Keeps `.to(device)` and layer swapping flexible while guaranteeing Python control flow (`if idx`, `tick`, convergence checks) is never silently frozen. Raises a clear error if a layer is not scriptable. | `src/flb_router/helpers/compiler.py` |
| **Router Outputs** | Returns `(sequence_out, final_laterals, final_backwards, *final_custom_vars)` alongside `last_iters()` and `last_ticks()` helpers | Returning final backward states and custom variables lets callers resume chunks or detached-state loops seamlessly and inspect how many settling passes each token used. | `src/flb_router/flb_router.py`, `src/backend/router.h/.cpp` |
| **Halting Rule** | Per-input adaptive settling via `max_iters` and `converge_fraction` (a float in `[0.0, 1.0]` or `None`) | Each layer returns a 0D boolean `converged` flag when `max_iters > 1`, and the stack halts once the required fraction agrees. Setting `max_iters=1` runs normal sequential mode on the exact same layer class. | `src/flb_router/flb_router.py`, `src/backend/router.cpp`, `src/backend/convergence.h/.cpp` |
| **Extra Variables** | Declared through `layer_vars` in `FlbRouter.__init__` using a scalar default (like `0` or `1.0`) or `"like_input"` | Passed as a masked length `L` list where lower slots (`j < idx`) expose current-pass upward reads, slot `idx` holds the layer's previous value, and upper slots (`j > idx`) are zeroed. Supports in-loop JEPA auxiliary losses and per-layer state tracking. | `src/flb_router/flb_router.py`, `src/backend/pass_state.h` |
| **Future Work (V3)** | Move from TorchScript to an AOTInductor or `torch.export` runtime, add a bounded speculation cap for async convergence, and explore multi-GPU pipeline placement | Combining cross-layer wavefront scheduling with fused Inductor kernels would close the training speed and VRAM gap against `torch.compile`, while capping speculative depth would trim early-halt overhead and inference VRAM. | Planned for V3 |

## V2 Backend Design

| Area | V2 Decision | Reasoning / Notes | Location |
| :--- | :--- | :--- | :--- |
| **Modular Architecture** | Split the C++ extension into focused modules for threading, stream management, convergence tracking, pass state packing, wavefront scheduling, orchestration, and Python bindings | Moving stream ownership into `stream_manager.h/.cpp`, convergence polling into `convergence.h/.cpp`, tensor packing into `pass_state.h`, and the DAG scheduler into `wavefront.h` keeps `router.cpp` short and focused on high-level orchestration. | `src/backend/` (`thread_pool.h`, `stream_manager.h/.cpp`, `convergence.h/.cpp`, `pass_state.h`, `wavefront.h`, `router.h/.cpp`, `bindings.cpp`) |
| **GIL Release** | Releases Python's Global Interpreter Lock when entering C++ `forward()` | Lets background C++ threads dispatch compiled `torch::jit::Module` layers across multiple CPU cores at the same time without stalling on Python. | `src/backend/bindings.cpp` |
| **Unified Wavefront Scheduling** | Single barrier-free dependency graph (`run_wavefront_dag`) driven by atomic counters per `(layer, pass)` node, shared by both single-pass and settling modes | Finishing a layer unlocks `(layer + 1, pass)` and `(layer - 1, pass + 1)` right away while preserving causal feedback timing (`tick = layer + 2 * pass`) and watching an atomic `pass_limit` to stop launching new passes when convergence hits. | `src/backend/wavefront.h`, `src/backend/router.cpp` |
| **Paired CUDA Streams** | `ceil(L / 2)` persistent non-blocking CUDA streams shared by adjacent layer pairs `(2k, 2k + 1)` | Cuts stream overhead in half while still letting every active layer in a wave execute concurrently on the GPU. | `src/backend/stream_manager.h/.cpp` |
| **Stream-Pinned Thread Pool** | Persistent pool of `min(ceil(L / 2), hardware_concurrency)` workers with one private queue per thread | Pinning Worker `k` strictly to Stream `k` stops threads from creating duplicate 8.125 MB cuBLAS workspaces across streams, avoiding over 550 MB of workspace buildup in benchmarks. | `src/backend/thread_pool.h`, `src/backend/router.cpp` |
| **Cross-Stream Sync & Safety** | Stack-allocated `StreamManager::LayerGuard` binds device and stream, waits on neighbor events, and calls `record_stream` on direct inputs, custom variables, and lower-layer stacked producer tensors | Runs before any per-layer zero allocation so every op lands on the right stream and PyTorch's caching allocator never recycles a tensor while an upper layer stream is still reading it. | `src/backend/stream_manager.h/.cpp`, `src/backend/router.cpp` |
| **Async Convergence & Rollback** | `ConvergenceTracker` reduces layer `converged` flags on the top layer's CUDA stream and copies 1 byte asynchronously into pinned host memory (`conv_host_buf_`) tracked by per-pass `CUDAEvent`s | Non-blocking `poll_and_reclaim` checks halting without stalling the GPU every pass, achieving up to `1.35x` median inference speedup over `Compiled Sync` on `conv_12L`. Speculative passes beyond `best_pass` are dropped on rollback and skipped by Autograd. | `src/backend/convergence.h/.cpp`, `src/backend/router.cpp` |
| **Thread-Local Modes & Fallbacks** | Workers inherit caller `GradMode` and `InferenceMode`, forward exceptions back to Python, and fall back to serial dispatch for single-layer or shared-weight stacks | Makes `torch.no_grad()` and error handling work reliably across threads while preventing race conditions if multiple depths share one module pointer. | `src/backend/wavefront.h`, `src/backend/router.cpp`, `src/backend/thread_pool.h` |
| **Memory & Backprop** | Automatic PyTorch Autograd across streams, eager reclamation of finished passes (`PassState::clear`), and user-controlled `.detach()` or chunking | Full BPTT training uses about 42% more peak VRAM than `torch.compile` on `xlarge_8L` due to unfused TorchScript activations and cross-stream lifetimes, while inference VRAM is 3.7% to 4.3% lower on heavy workloads and `chunk_2` JEPA cuts VRAM by 59.4% for a 7.6% latency cost. | `src/backend/pass_state.h`, `src/backend/router.cpp`, `src/backend/stream_manager.cpp`, `src/backend/convergence.cpp` |
| **Resource Caching** | Persistent CUDA streams, layer events, done events, convergence events, pinned host buffer, and a single shared 0D zero tensor for masked slots | Reuses GPU sync objects across passes and avoids per-step dummy zero allocations on mixed-shape stacks. V1's cached 0D `idx` and `tick` tensors were removed once V2 switched to native `int64_t` arguments. | `src/backend/stream_manager.h/.cpp`, `src/backend/convergence.h/.cpp`, `src/backend/pass_state.h`, `src/flb_router/flb_router.py` |
| **Debugging** | Built-in `debug=True` flag protected by a mutex in C++ | Logs each `(tick, layer, step)` in sequential mode or `(token, tick, layer, iter)` in settling mode cleanly without scrambling console output across worker threads. | `src/backend/router.h/.cpp` |

## Build Instructions

Activate your Conda environment with PyTorch (with CUDA if running on GPU), install the Python dependencies, and compile the C++ extension in editable mode.

```bash
conda activate FLB-Router
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

To do a clean rebuild after editing any C++ backend files, clear build/ first.

```bash
rm -rf build/ && pip install --no-build-isolation --no-deps -e .
```

## Run Instructions
Testing

Run the full parity and unit test suite across CPU (and CUDA automatically when a GPU is available).

```bash
pytest -v
```

Run a subset of tests matching a keyword (for example convergence or stacked stream tests).

```bash
pytest -v -k "convergence"
```

Clean rebuild and run all tests in one command.

```bash
rm -rf build/ && pip install --no-build-isolation --no-deps -e . && pytest -v
```

## Benchmarks & Plotting

All GPU benchmarks require CUDA and write CSV files to src/benchmarks/results/ and PNG figures to src/benchmarks/plots/.

Run the full benchmark suite in isolated subprocesses and generate plots using median timings (recommended to filter single-trial desktop GPU spikes).

```bash
python src/benchmarks/run_all.py --metric median
```

Run the full suite with mean timings and standard deviation error bars, or skip plot generation.

```bash
python src/benchmarks/run_all.py --metric mean
python src/benchmarks/run_all.py --skip-plots
```

Run only specific stages (sequential, jepa, convergence, plots).

```bash
python src/benchmarks/run_all.py --only sequential plots --metric median
```

Run any individual benchmark script directly.

```bash
python src/benchmarks/sequential.py
python src/benchmarks/jepa_training.py
python src/benchmarks/convergence.py
```

Regenerate plots from existing CSV files without re-running the benchmarks.

```bash
python src/benchmarks/plot_results.py --metric median
python src/benchmarks/plot_results.py --metric mean
```

## Code Layout

* README.md - Project overview, V2 design decisions, build/run commands, and repository layout.
* AI_USAGE.md - Disclosure log of AI tooling, generated components, and verification methods.
* setup.py - Build script compiling the C++/CUDA extension (flb_router._C) via PyTorch cpp_extension.
* requirements.txt - Python package dependencies for the Conda environment.

* src/
   * flb_router/ - Main Python package directory.
      * __init__.py - Exposes FlbRouter.
      * flb_router.py - PyTorch nn.Module interface, argument validation, custom variable setup, and lazy compilation trigger.
      * helpers/ - Internal frontend utilities.
         * __init__.py - Package initializer for helpers.
         * compiler.py - Lazy torch.jit.script compiler cached by layer IDs, device, dtype, and train/eval mode with shared-module deduplication.

   * backend/ - C++/CUDA extension source directory.
      * bindings.cpp - Pybind11 bridge exposing Router to Python and releasing the GIL during forward().
      * router.h & router.cpp - Top-level C++ orchestrator validating inputs and driving single-pass and settling wavefronts.
      * wavefront.h - Barrier-free atomic DAG scheduler (run_wavefront_dag) plus serial tick and pass fallbacks.
      * thread_pool.h - Persistent stream-pinned worker pool with one private queue per thread.
      * stream_manager.h & stream_manager.cpp - Paired CUDA stream pool, layer completion events, and RAII LayerGuard for cross-stream memory safety.
      * convergence.h & convergence.cpp - ConvergenceTracker managing GPU vote reduction, pinned host polling, safe pass reclamation, and rollback.
      * pass_state.h - RunConfig, InitialState, PassState, and destination-indexed input/output packing helpers.

   * tests/ - Parity and unit test suite.
      * reference.py - Isolated pure Python reference implementation of the V2 wavefront loop.
      * blocks.py - Test layer modules covering standard, resizing, custom-variable, converging, stacked-stream, and multiscale-decoder signatures.
      * helpers.py - Shared device selection, input cloning, and output/gradient parity assertion helpers.
      * test_router.py - Pytest suite checking CPU and CUDA forward/backward parity, convergence rollback, stacked streams, and error handling.

   * benchmarks/ - GPU benchmark suite and figure generation.
      * common.py - Shared CUDA event timing harness, GPU warmup, CSV writer, and FLB/TriadicAttention/JEPA blocks.
      * sequential.py - Sequential wavefront inference and BPTT training benchmark across 6 model sizes.
      * jepa_training.py - Heterogeneous JEPA and MultiscaleDecoder training benchmark comparing continuous, chunk_2, and chunk_1 modes.
      * convergence.py - Adaptive early-halting and async rollback benchmark sweeping settling iterations for inference and training.
      * plot_results.py - Generates presentation PNG figures from saved CSVs using mean or median timings.
      * run_all.py - Runs selected or all benchmark stages in isolated subprocesses and regenerates plots.
      * results/ - Saved benchmark CSV outputs.
      * plots/ - Generated PNG figures.