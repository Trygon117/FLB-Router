#include "stream_manager.h"

namespace flb_router {

#ifdef WITH_CUDA
namespace {

void record_if_cuda(const torch::Tensor& tensor, const c10::cuda::CUDAStream& stream) {
    if (tensor.defined() && tensor.is_cuda()) {
        tensor.record_stream(stream.unwrap());
    }
}

void record_list_if_cuda(
    const std::vector<torch::Tensor>& tensors,
    const c10::cuda::CUDAStream& stream
) {
    for (const auto& tensor : tensors) {
        record_if_cuda(tensor, stream);
    }
}

void record_lower_layers(
    const std::vector<torch::Tensor>& tensors,
    int64_t start_layer,
    int64_t end_layer,
    int64_t dst_stream_idx,
    const c10::cuda::CUDAStream& dst_stream
) {
    for (int64_t producer = start_layer; producer < end_layer; ++producer) {
        if ((producer / 2) != dst_stream_idx) {
            record_if_cuda(tensors[producer], dst_stream);
        }
    }
}

} // namespace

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
        streams_.push_back(c10::cuda::getStreamFromPool(false, dev_idx));
    }

    layer_events_.clear();
    layer_events_.reserve(num_layers);
    for (int64_t layer = 0; layer < num_layers; ++layer) {
        layer_events_.emplace_back();
    }

    done_events_.clear();
    done_events_.reserve(num_streams);
    for (int64_t idx = 0; idx < num_streams; ++idx) {
        done_events_.emplace_back();
    }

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
        caller_stream_.reset();
        return;
    }

    active_ = true;
    const auto dev_idx = x.device().index();
    c10::cuda::CUDAGuard device_guard(x.device());

    caller_stream_.emplace(c10::cuda::getCurrentCUDAStream(dev_idx));
    ensure_initialized(dev_idx, config.num_layers);

    // Ensure every worker stream waits until caller_stream_ finishes producing inputs.
    start_event_.record(*caller_stream_);
    for (auto& stream : streams_) {
        start_event_.block(stream);
    }

    if (config.stack.forwards) {
        for (const auto& stream : streams_) {
            x.record_stream(stream.unwrap());
        }
    } else {
        x.record_stream(streams_[0].unwrap());
    }

    for (int64_t layer = 0; layer < static_cast<int64_t>(init_state.laterals.size()); ++layer) {
        record_if_cuda(init_state.laterals[layer], streams_[layer / 2]);
    }

    // init_state.backwards[layer] feeds layer - 1 on pass 0
    // (and layer itself at slot layer - 1 when stack_backwards is enabled).
    for (int64_t layer = 1; layer < static_cast<int64_t>(init_state.backwards.size()); ++layer) {
        const int64_t dst_stream = (layer - 1) / 2;
        record_if_cuda(init_state.backwards[layer], streams_[dst_stream]);
        if (config.stack.backwards && (layer / 2) != dst_stream) {
            record_if_cuda(init_state.backwards[layer], streams_[layer / 2]);
        }
    }

    for (const auto& var_per_layer : init_state.vars) {
        for (int64_t layer = 0; layer < static_cast<int64_t>(var_per_layer.size()); ++layer) {
            record_if_cuda(var_per_layer[layer], streams_[layer / 2]);
        }
    }

    // Shared zero tensors can appear in masked upper slots on any worker stream.
    for (const auto& zero_tensor : config.var_zeros) {
        for (const auto& stream : streams_) {
            record_if_cuda(zero_tensor, stream);
        }
    }
    for (const auto& stream : streams_) {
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

    device_guard_.set_device(c10::Device(c10::kCUDA, manager.cuda_device_));
    const int64_t stream_idx = layer / 2;
    const auto& stream = manager.streams_[stream_idx];
    stream_guard_.reset_stream(stream);

    // Wait on the layer below if it produced our forward input on a different stream.
    if (layer > 0 && ((layer - 1) / 2) != stream_idx) {
        manager.layer_events_[layer - 1].block(stream);
        record_if_cuda(cur_pass.forwards[layer - 1], stream);
    }

    // Wait on the layer above if it produced our backward input on a different stream
    // (either from the previous pass or carried over from the previous token).
    if (layer + 1 < config.num_layers && wait_bwd_above && ((layer + 1) / 2) != stream_idx) {
        manager.layer_events_[layer + 1].block(stream);
        record_if_cuda(bwd_above, stream);
    }

    // Upward reads from lower producer layers (< layer) are ordered transitively
    // through layer_events_, so we only need record_stream to protect GPU lifetimes.
    for (const auto& var_slots : cur_pass.custom) {
        record_lower_layers(var_slots, 0, layer, stream_idx, stream);
    }

    if (config.stack.forwards) {
        record_lower_layers(cur_pass.forwards, 0, layer, stream_idx, stream);
    }
    if (config.stack.laterals) {
        record_lower_layers(cur_pass.laterals, 0, layer, stream_idx, stream);
    }
    if (config.stack.backwards) {
        // Destination slots j < layer - 1 read cur_pass.backwards[p] for p = 1..layer - 1.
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

    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, cuda_device_));
    for (size_t idx = 0; idx < streams_.size(); ++idx) {
        done_events_[idx].record(streams_[idx]);
        done_events_[idx].block(*caller_stream_);
    }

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