#include "cuda_context.h"

namespace flb_router {

#ifdef WITH_CUDA
void CudaContext::ensure_initialized(c10::DeviceIndex dev_idx, int64_t num_layers) {
    const int64_t num_streams = (num_layers + 1) / 2;
    if (cuda_device_ == dev_idx &&
        static_cast<int64_t>(streams_.size()) == num_streams &&
        static_cast<int64_t>(layer_events_.size()) == num_layers) {
        return;
    }

    streams_.clear();
    streams_.reserve(num_streams);
    for (int64_t k = 0; k < num_streams; ++k) {
        streams_.push_back(c10::cuda::getStreamFromPool(false, dev_idx));
    }

    layer_events_.clear();
    layer_events_.reserve(num_layers);
    for (int64_t i = 0; i < num_layers; ++i) {
        layer_events_.emplace_back();
    }

    done_events_.clear();
    done_events_.reserve(num_streams);
    for (int64_t k = 0; k < num_streams; ++k) {
        done_events_.emplace_back();
    }

    start_event_ = at::cuda::CUDAEvent();
    cuda_device_ = dev_idx;
}
#endif

void CudaContext::begin_pass(const torch::Tensor& x, int64_t num_layers) {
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
    ensure_initialized(dev_idx, num_layers);

    start_event_.record(*caller_stream_);
    start_event_.block(streams_[0]);
    x.record_stream(streams_[0].unwrap());
#else
    (void)x;
    (void)num_layers;
    active_ = false;
#endif
}

CudaContext::LayerGuard::LayerGuard(
    CudaContext& ctx,
    int64_t layer_idx,
    int64_t step_idx,
    int64_t num_layers,
    std::vector<torch::Tensor>& f_state,
    std::vector<torch::Tensor>& b_state
) {
#ifdef WITH_CUDA
    if (!ctx.active_) {
        return;
    }

    device_guard_.set_device(c10::Device(c10::kCUDA, ctx.cuda_device_));
    const int64_t s_idx = layer_idx / 2;
    stream_guard_.reset_stream(ctx.streams_[s_idx]);

    // Wait on the layer below if it produced f_state on a different stream.
    if (layer_idx > 0 && ((layer_idx - 1) / 2) != s_idx) {
        ctx.layer_events_[layer_idx - 1].block(ctx.streams_[s_idx]);
        f_state[layer_idx - 1].record_stream(ctx.streams_[s_idx].unwrap());
    }

    // Wait on the layer above if it produced b_state on a different stream.
    if (layer_idx + 1 < num_layers && step_idx > 0 && ((layer_idx + 1) / 2) != s_idx) {
        ctx.layer_events_[layer_idx + 1].block(ctx.streams_[s_idx]);
        b_state[layer_idx + 1].record_stream(ctx.streams_[s_idx].unwrap());
    }
#else
    (void)ctx;
    (void)layer_idx;
    (void)step_idx;
    (void)num_layers;
    (void)f_state;
    (void)b_state;
#endif
}

void CudaContext::mark_layer_done(int64_t layer_idx) {
#ifdef WITH_CUDA
    if (!active_) {
        return;
    }
    const int64_t s_idx = layer_idx / 2;
    layer_events_[layer_idx].record(streams_[s_idx]);
#else
    (void)layer_idx;
#endif
}

void CudaContext::end_pass(
    std::vector<torch::Tensor>& top_outputs,
    std::vector<torch::Tensor>& l_state
) {
#ifdef WITH_CUDA
    if (!active_) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, cuda_device_));
    for (size_t k = 0; k < streams_.size(); ++k) {
        done_events_[k].record(streams_[k]);
        done_events_[k].block(*caller_stream_);
    }

    for (auto& t_out : top_outputs) {
        t_out.record_stream(caller_stream_->unwrap());
    }
    for (auto& l_out : l_state) {
        l_out.record_stream(caller_stream_->unwrap());
    }
#else
    (void)top_outputs;
    (void)l_state;
#endif
}

} // namespace flb_router