# AI Usage Disclosure

In compliance with DSCI-650 project guidelines, this document outlines how AI tools were used during the design, implementation, and testing of FLB-Router.

## Tools Used

* **Gemini** served as an interactive design and coding collaborator throughout development. It was used to bounce around architecture ideas, draft C++ and Python implementation code, refactor modules for readability, and build out the benchmark and plotting scripts.

## Division of Work

### Architecture, Systems Decisions, and Debugging (Human-Led)

* Defined the core problem and all V1/V2 requirements, including triadic signal flow, destination-indexed stacked streams, custom per-layer variables, chunked state resumption, and per-token adaptive convergence.
* Directed the backend system design and file boundaries, including pinning worker threads to paired CUDA streams to stop duplicate cuBLAS workspace growth, keeping the Python reference loop isolated from the router so parity tests stay independent, and splitting the C++ backend into focused modules (`router`, `wavefront`, `thread_pool`, `stream_manager`, `convergence`, and `pass_state`).
* Ran all builds, tests, and RTX 3080 benchmarks locally, caught edge cases during testing (such as compiler cache invalidation when swapping layers and TorchScript zero-gradient behavior on unused outputs), and analyzed performance tradeoffs like TorchScript versus `torch.compile` fusion in training and speculative overshoot in early halting.

### Implementation, Refactoring, and Tooling (AI-Assisted)

* Drafted the Pybind11 bindings (`src/backend/bindings.cpp`), build configuration (`setup.py`), and much of the C++ boilerplate for CUDA stream guards, event synchronization, and pinned-memory convergence polling.
* Assisted with large structural refactors across `src/backend/`, `src/flb_router/`, and `src/tests/` to reduce duplicated code, clean up parameter lists, and improve naming clarity.
* Generated the benchmark scripts and matplotlib figure code in `src/benchmarks/` and helped organize the `README.md` documentation.

## Verification and Quality Control

* **Automated Parity Testing** All 66 `pytest` cases run on both CPU and CUDA, checking forward outputs and backward gradients against an isolated pure Python reference implementation (`src/tests/reference.py`) using `torch.allclose` (`1e-5` forward, `1e-4` backward).
* **End-to-End GPU Benchmarking** Re-ran the full sequential, JEPA, and adaptive convergence suites in isolated subprocesses on an NVIDIA GeForce RTX 3080 after the final refactor, tracking median timings and peak VRAM to confirm there were no speed or memory regressions.
* **Build and Code Review** Verified clean compilation under C++20 (`-O3 -std=c++20`) with CUDA enabled and reviewed every module in `src/backend/` and `src/flb_router/` to ensure the logic and memory lifetimes are clear and defensible.