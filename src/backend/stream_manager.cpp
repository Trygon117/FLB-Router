#include "stream_manager.h"

namespace flb_router {

#ifdef WITH_CUDA
namespace {

// Protects a single GPU tensor so PyTorch's allocator won't recycle it while `stream` is still reading it.
void record_if_cuda(const torch::Tensor& tensor, const c10::cuda::CUDAStream& stream) {
    // defined() checks the tensor is not empty, and is_cuda() checks it lives on a GPU.
    if (tensor.defined() && tensor.is_cuda()) {
        // unwrap() converts CUDAStream to PyTorch's generic Stream type for record_stream().
        tensor.record_stream(stream.unwrap());
    }
}

// Runs record_if_cuda() on every tensor in a vector.
void record_list_if_cuda(
    const std::vector<torch::Tensor>& tensors,
    const c10::cuda::CUDAStream& stream
) {
    for (const auto& tensor : tensors) {
        record_if_cuda(tensor, stream);
    }
}

// Protects tensors produced by earlier layers [start_layer, end_layer) that ran on a different stream.
void record_lower_layers(
    const std::vector<torch::Tensor>& tensors,
    int64_t start_layer,
    int64_t end_layer,
    int64_t dst_stream_idx,
    const c10::cuda::CUDAStream& dst_stream
) {
    for (int64_t producer = start_layer; producer < end_layer; ++producer) {
        if ((producer / 2) != dst_stream_idx) {
            // Tells the allocator to keep this lower layer's tensor alive until dst_stream finishes.
            record_if_cuda(tensors[producer], dst_stream);
        }
    }
}

} // namespace

// Lazily allocates ceil(L / 2) worker streams and reusable GPU sync events for this device and layer count.
void StreamManager::ensure_initialized(c10::DeviceIndex dev_idx, int64_t num_layers) {
    const int64_t num_streams = (num_layers + 1) / 2;
    if (cuda_device_ == dev_idx &&
        static_cast<int64_t>(streams_.size()) == num_streams &&
        static_cast<int64_t>(layer_events_.size()) == num_layers) {
        return;
    }

    streams_.clear();
    streams_.reserve(num_streams);
    for (int64_t idx = 0; idx < num_streams; ++idx) {
        // Grabs a normal-priority (isHighPriority=false) CUDA stream from PyTorch's stream pool.
        streams_.push_back(c10::cuda::getStreamFromPool(false, dev_idx));
    }

    layer_events_.clear();
    layer_events_.reserve(num_layers);
    for (int64_t layer = 0; layer < num_layers; ++layer) {
        // Constructs a fresh reusable CUDAEvent marker for this layer.
        layer_events_.emplace_back();
    }

    done_events_.clear();
    done_events_.reserve(num_streams);
    for (int64_t idx = 0; idx < num_streams; ++idx) {
        // Constructs a fresh reusable CUDAEvent marker for this worker stream's finish fence.
        done_events_.emplace_back();
    }

    // Resets the starting fence event used to sync worker streams with Python's caller stream.
    start_event_ = at::cuda::CUDAEvent();
    cuda_device_ = dev_idx;
}
#endif

void StreamManager::begin_pass(
    const torch::Tensor& x,
    const RunConfig& config,
    const InitialState& init_state
) {
#ifdef WITH_CUDA
    if (!x.is_cuda()) {
        active_ = false;
        // Clears the std::optional so no stale caller stream is kept around on CPU runs.
        caller_stream_.reset();
        return;
    }

    active_ = true;
    // Reads the numeric GPU ID (e.g., 0) where x lives.
    const auto dev_idx = x.device().index();
    // Sets the active CUDA device for this scope and restores the previous GPU on exit.
    c10::cuda::CUDAGuard device_guard(x.device());

    // Saves whichever CUDA stream Python was using right before entering C++.
    caller_stream_.emplace(c10::cuda::getCurrentCUDAStream(dev_idx));
    // Creates worker streams and CUDA events once (no-op on later calls with the same setup).
    ensure_initialized(dev_idx, config.num_layers);

    // Ensure every worker stream waits until caller_stream_ finishes producing inputs.
    // record() drops a GPU marker into Python's stream after all queued input work.
    start_event_.record(*caller_stream_);
    for (auto& stream : streams_) {
        // block() makes this worker stream wait on the GPU for that marker (no CPU stall).
        start_event_.block(stream);
    }

    // Tells PyTorch's allocator which worker streams will read x so its memory stays alive.
    if (config.stack.forwards) {
        for (const auto& stream : streams_) {
            x.record_stream(stream.unwrap());
        }
    } else {
        x.record_stream(streams_[0].unwrap());
    }

    // Protects each initial lateral tensor on the paired stream that runs its layer.
    for (int64_t layer = 0; layer < static_cast<int64_t>(init_state.laterals.size()); ++layer) {
        record_if_cuda(init_state.laterals[layer], streams_[layer / 2]);
    }

    // init_state.backwards[layer] feeds layer - 1 on pass 0
    // (and layer itself at slot layer - 1 when stack_backwards is enabled).
    for (int64_t layer = 1; layer < static_cast<int64_t>(init_state.backwards.size()); ++layer) {
        const int64_t dst_stream = (layer - 1) / 2;
        // Protects this backward tensor on the stream of the layer below (layer - 1).
        record_if_cuda(init_state.backwards[layer], streams_[dst_stream]);
        if (config.stack.backwards && (layer / 2) != dst_stream) {
            // Also protects it on this layer's own stream when stacked backwards are enabled.
            record_if_cuda(init_state.backwards[layer], streams_[layer / 2]);
        }
    }

    // Protects each initial custom variable tensor on its layer's assigned stream.
    for (const auto& var_per_layer : init_state.vars) {
        for (int64_t layer = 0; layer < static_cast<int64_t>(var_per_layer.size()); ++layer) {
            record_if_cuda(var_per_layer[layer], streams_[layer / 2]);
        }
    }

    // Shared zero tensors can appear in masked upper slots on any worker stream.
    for (const auto& zero_tensor : config.var_zeros) {
        for (const auto& stream : streams_) {
            // Keeps each shared custom-var zero tensor alive across every worker stream.
            record_if_cuda(zero_tensor, stream);
        }
    }
    for (const auto& stream : streams_) {
        // Keeps the shared stack_zero padding tensor alive across every worker stream.
        record_if_cuda(config.stack.zero, stream);
    }
#else
    (void)x;
    (void)config;
    (void)init_state;
    active_ = false;
#endif
}

StreamManager::LayerGuard::LayerGuard(
    StreamManager& manager,
    int64_t layer,
    bool wait_bwd_above,
    const RunConfig& config,
    const PassState& cur_pass,
    const torch::Tensor& bwd_above
) {
#ifdef WITH_CUDA
    if (!manager.active_) {
        return;
    }

    // Binds this worker thread to the target GPU until LayerGuard goes out of scope.
    device_guard_.set_device(c10::Device(c10::kCUDA, manager.cuda_device_));
    const int64_t stream_idx = layer / 2;
    const auto& stream = manager.streams_[stream_idx];
    // Switches this worker thread onto this layer's paired CUDA stream until LayerGuard exits.
    stream_guard_.reset_stream(stream);

    // Wait on the layer below if it produced our forward input on a different stream.
    if (layer > 0 && ((layer - 1) / 2) != stream_idx) {
        // GPU-side wait until layer - 1's completion marker fires (no CPU stall).
        manager.layer_events_[layer - 1].block(stream);
        // Protects layer - 1's forward output tensor from being recycled while we read it.
        record_if_cuda(cur_pass.forwards[layer - 1], stream);
    }

    // Wait on the layer above if it produced our backward input on a different stream
    // (either from the previous pass or carried over from the previous token).
    if (layer + 1 < config.num_layers && wait_bwd_above && ((layer + 1) / 2) != stream_idx) {
        // GPU-side wait until layer + 1's completion marker fires (no CPU stall).
        manager.layer_events_[layer + 1].block(stream);
        // Protects layer + 1's backward output tensor while we read it.
        record_if_cuda(bwd_above, stream);
    }

    // Upward reads from lower producer layers (< layer) are ordered transitively
    // through layer_events_, so we only need record_stream to protect GPU lifetimes.
    for (const auto& var_slots : cur_pass.custom) {
        // Calls record_stream on lower layers' custom tensors produced on other streams.
        record_lower_layers(var_slots, 0, layer, stream_idx, stream);
    }

    if (config.stack.forwards) {
        // Calls record_stream on lower layers' forward tensors produced on other streams.
        record_lower_layers(cur_pass.forwards, 0, layer, stream_idx, stream);
    }
    if (config.stack.laterals) {
        // Calls record_stream on lower layers' lateral tensors produced on other streams.
        record_lower_layers(cur_pass.laterals, 0, layer, stream_idx, stream);
    }
    if (config.stack.backwards) {
        // Destination slots j < layer - 1 read cur_pass.backwards[p] for p = 1..layer - 1.
        // Calls record_stream on lower layers' backward tensors produced on other streams.
        record_lower_layers(cur_pass.backwards, 1, layer, stream_idx, stream);
    }
#else
    (void)manager;
    (void)layer;
    (void)wait_bwd_above;
    (void)config;
    (void)cur_pass;
    (void)bwd_above;
#endif
}

void StreamManager::mark_layer_done(int64_t layer) {
#ifdef WITH_CUDA
    if (!active_) {
        return;
    }
    // Drops a GPU completion marker on this layer's stream so neighbor layers can wait on it.
    layer_events_[layer].record(streams_[layer / 2]);
#else
    (void)layer;
#endif
}

void StreamManager::end_pass(
    const std::vector<torch::Tensor>& top_outputs,
    const std::vector<torch::Tensor>& final_laterals,
    const std::vector<torch::Tensor>& final_backwards,
    const std::vector<std::vector<torch::Tensor>>& final_custom
) {
#ifdef WITH_CUDA
    if (!active_) {
        return;
    }

    // Sets the active GPU for this scope before recording and blocking on finish events.
    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, cuda_device_));
    for (size_t idx = 0; idx < streams_.size(); ++idx) {
        // Drops a completion marker at the end of this worker stream.
        done_events_[idx].record(streams_[idx]);
        // Makes Python's caller stream wait on the GPU until this worker stream finishes.
        done_events_[idx].block(*caller_stream_);
    }

    // Tells PyTorch's allocator to keep all returned output tensors alive for Python's stream.
    record_list_if_cuda(top_outputs, *caller_stream_);
    record_list_if_cuda(final_laterals, *caller_stream_);
    record_list_if_cuda(final_backwards, *caller_stream_);
    for (const auto& var_slots : final_custom) {
        record_list_if_cuda(var_slots, *caller_stream_);
    }
#else
    (void)top_outputs;
    (void)final_laterals;
    (void)final_backwards;
    (void)final_custom;
#endif
}

} // namespace flb_router