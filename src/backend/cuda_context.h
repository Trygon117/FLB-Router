#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <torch/extension.h>

#ifdef WITH_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace flb_router {

// Owns persistent paired CUDA streams and synchronization events for a Router.
// On CPU-only inputs or CPU-only builds, all methods become safe no-ops.
class CudaContext {
public:
    // Stack-allocated RAII guard that binds a worker thread to the right GPU
    // device and paired stream, then inserts cross-stream event waits.
    class LayerGuard {
    public:
        LayerGuard(
            CudaContext& ctx,
            int64_t layer_idx,
            int64_t step_idx,
            int64_t num_layers,
            std::vector<torch::Tensor>& f_state,
            std::vector<torch::Tensor>& b_state
        );

        LayerGuard(const LayerGuard&) = delete;
        LayerGuard& operator=(const LayerGuard&) = delete;

    private:
#ifdef WITH_CUDA
        // Order matters: device_guard_ constructs first and destroys last.
        c10::cuda::OptionalCUDAGuard device_guard_;
        c10::cuda::OptionalCUDAStreamGuard stream_guard_;
#endif
    };

    // Prepare cached streams/events and fence the input tensor onto stream 0.
    void begin_pass(const torch::Tensor& x, int64_t num_layers);

    // Record completion of layer_idx on its assigned stream.
    void mark_layer_done(int64_t layer_idx);

    // Fence all worker streams back onto the caller stream and protect output lifetimes.
    void end_pass(
        std::vector<torch::Tensor>& top_outputs,
        std::vector<torch::Tensor>& l_state
    );

    bool is_active() const { return active_; }

private:
#ifdef WITH_CUDA
    void ensure_initialized(c10::DeviceIndex dev_idx, int64_t num_layers);

    c10::DeviceIndex cuda_device_ = -1;
    std::optional<c10::cuda::CUDAStream> caller_stream_;
    std::vector<c10::cuda::CUDAStream> streams_;
    std::vector<at::cuda::CUDAEvent> layer_events_;
    std::vector<at::cuda::CUDAEvent> done_events_;
    at::cuda::CUDAEvent start_event_;
#endif
    bool active_ = false;
};

} // namespace flb_router