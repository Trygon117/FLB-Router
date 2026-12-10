#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include <torch/extension.h>

#ifdef WITH_CUDA
#include <ATen/cuda/CUDAEvent.h>
#endif

#include "pass_state.h"
#include "stream_manager.h"

namespace flb_router {

// Manages adaptive settling checks, non-blocking GPU pinned-memory polling,
// safe pass reclamation, and rollback selection across a token's passes.
class ConvergenceTracker {
public:
    ConvergenceTracker() = default;
    ConvergenceTracker(const ConvergenceTracker&) = delete;
    ConvergenceTracker& operator=(const ConvergenceTracker&) = delete;

    // Convert converge_fraction in (0, 1] into the required layer vote count.
    static int64_t compute_required_votes(double converge_fraction, int64_t num_layers);

    // Ensure pinned host flags and CUDA events are sized for up to max_iters passes.
    void prepare(int64_t max_iters, const StreamManager& streams);

    // Reset per-token tracking state before launching a token's settling passes.
    void begin_token(int64_t max_iters, bool check_convergence, int64_t required_votes);

    // Atomic pass cap watched by run_wavefront_dag to stop launching speculative passes.
    const std::atomic<int64_t>& pass_limit() const { return pass_limit_; }

    // Synchronous check used by the serial fallback path.
    bool check_serial_pass(
        int64_t pass,
        int64_t top_layer,
        const std::vector<torch::Tensor>& conv_flags,
        const StreamManager& streams
    );

    // Queue vote reduction on GPU (or evaluate on CPU) when the top layer finishes a pass.
    void on_top_layer_done(
        int64_t pass,
        int64_t top_layer,
        const std::vector<torch::Tensor>& conv_flags,
        const StreamManager& streams
    );

    // Non-blocking poll of completed passes and safe reclamation of non-converged passes.
    void poll_and_reclaim(
        int64_t layer,
        int64_t top_layer,
        const StreamManager& streams,
        std::vector<PassState>& passes
    );

    // Wait on any remaining pending convergence events and return the winning pass index.
    int64_t finalize_token(const StreamManager& streams);

private:
    void record_gpu_check(
        int64_t pass,
        int64_t top_layer,
        const std::vector<torch::Tensor>& conv_flags,
        const StreamManager& streams
    );
    int poll_gpu_result(int64_t pass, const StreamManager& streams);
    bool sync_gpu_result(int64_t pass, const StreamManager& streams);

    bool enabled_ = false;
    int64_t max_iters_ = 1;
    int64_t required_votes_ = 1;

    std::atomic<int64_t> pass_limit_{1};
    std::atomic<int64_t> top_completed_{-1};
    std::vector<int8_t> cpu_results_; // -1 pending, 0 false, 1 true

    std::mutex state_mutex_;
    int64_t next_to_check_ = 0;
    int64_t next_to_clear_ = 0;
    int64_t first_converged_ = -1;

#ifdef WITH_CUDA
    c10::DeviceIndex cuda_device_ = -1;
    std::vector<at::cuda::CUDAEvent> conv_events_;
    torch::Tensor conv_host_buf_;
#endif
};

} // namespace flb_router