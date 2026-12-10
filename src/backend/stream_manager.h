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

#include "pass_state.h"

namespace flb_router {

// Owns persistent paired CUDA streams (ceil(L / 2)) and synchronization events.
// On CPU inputs or CPU-only builds, every method becomes a safe no-op.
class StreamManager {
public:
    // Stack-allocated RAII guard that binds a worker thread to the layer's GPU
    // device and paired stream, waits on neighbor events, and registers cross-stream
    // tensor reads with PyTorch's caching allocator.
    class LayerGuard {
    public:
        LayerGuard(
            StreamManager& manager,
            int64_t layer,
            bool wait_bwd_above,
            const RunConfig& config,
            const PassState& cur_pass,
            const torch::Tensor& bwd_above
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

    // Prepare paired streams/events and fence x plus initial states onto worker streams.
    void begin_pass(
        const torch::Tensor& x,
        const RunConfig& config,
        const InitialState& init_state
    );

    // Record completion of layer on its assigned stream.
    void mark_layer_done(int64_t layer);

    // Fence all worker streams back onto the caller stream and protect output lifetimes.
    void end_pass(
        const std::vector<torch::Tensor>& top_outputs,
        const std::vector<torch::Tensor>& final_laterals,
        const std::vector<torch::Tensor>& final_backwards,
        const std::vector<std::vector<torch::Tensor>>& final_custom
    );

    bool is_active() const { return active_; }

#ifdef WITH_CUDA
    c10::DeviceIndex device_index() const { return cuda_device_; }
    const c10::cuda::CUDAStream& stream_for_layer(int64_t layer) const {
        return streams_[layer / 2];
    }
#endif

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