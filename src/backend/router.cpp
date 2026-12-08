#include "router.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <iostream>
#include <thread>
#include <unordered_set>

#include <c10/core/InferenceMode.h>

namespace flb_router {

Router::Router(bool debug) : debug_(debug) {}

void Router::set_layers(const std::vector<torch::jit::Module>& layers) {
    TORCH_CHECK(!layers.empty(), "FlbRouter requires at least one layer.");
    layers_ = layers;

    idx_tensors_.clear();
    idx_tensors_.reserve(layers_.size());
    auto cpu_long = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);

    // Detect if any two depths share the exact same TorchScript module pointer.
    std::unordered_set<const void*> seen_modules;
    has_shared_layers_ = false;
    for (size_t i = 0; i < layers_.size(); ++i) {
        idx_tensors_.push_back(torch::tensor(static_cast<int64_t>(i), cpu_long));
        const void* ptr = layers_[i]._ivalue().get();
        if (!seen_modules.insert(ptr).second) {
            has_shared_layers_ = true;
        }
    }

    // At most ceil(L / 2) layers can be active simultaneously in the wavefront.
    const size_t max_active = (layers_.size() + 1) / 2;
    const size_t hw_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t target_threads = std::min(max_active, hw_threads);

    if (!has_shared_layers_ && layers_.size() > 1 && target_threads > 1) {
        if (!pool_ || pool_->size() != target_threads) {
            pool_ = std::make_unique<ThreadPool>(target_threads);
        }
    } else {
        pool_.reset();
    }
}

void Router::ensure_tick_cache(int64_t total_ticks) {
    auto cpu_long = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    while (static_cast<int64_t>(tick_tensors_.size()) < total_ticks) {
        int64_t t = static_cast<int64_t>(tick_tensors_.size());
        tick_tensors_.push_back(torch::tensor(t, cpu_long));
    }
}

void Router::run_layer_step(
    int64_t i,
    int64_t s,
    int64_t num_layers,
    int64_t seq_dim,
    bool keepdim,
    const torch::Tensor& x,
    std::vector<torch::Tensor>& f_state,
    std::vector<torch::Tensor>& l_state,
    std::vector<torch::Tensor>& b_state,
    std::vector<torch::Tensor>& top_outputs
) {
    const int64_t t = i + 2 * s;
    if (debug_) {
        std::lock_guard<std::mutex> lock(debug_mutex_);
        std::cout << "[FlbRouter | Tick " << t << "] L" << i << "(s=" << s << ")" << std::endl;
    }

    // Bind this thread to the layer's GPU device/stream and wait on cross-stream neighbors.
    CudaContext::LayerGuard guard(cuda_ctx_, i, s, num_layers, f_state, b_state);

    torch::Tensor f_in = (i == 0)
        ? (keepdim ? x.narrow(seq_dim, s, 1) : x.select(seq_dim, s))
        : f_state[i - 1];

    torch::Tensor l_in = (s == 0) ? torch::zeros_like(f_in) : l_state[i];
    torch::Tensor b_in = (i == num_layers - 1 || s == 0)
        ? torch::zeros_like(f_in)
        : b_state[i + 1];

    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(5);
    inputs.emplace_back(f_in);
    inputs.emplace_back(l_in);
    inputs.emplace_back(b_in);
    inputs.emplace_back(idx_tensors_[i]);
    inputs.emplace_back(tick_tensors_[t]);

    auto out_iv = layers_[i].forward(inputs);
    TORCH_CHECK(
        out_iv.isTuple(),
        "Layer ", i, " must return a 3-tuple (forward_out, lateral_out, backward_out)."
    );
    const auto& elems = out_iv.toTuple()->elements();
    TORCH_CHECK(
        elems.size() == 3,
        "Layer ", i, " returned ", elems.size(), " outputs, expected 3."
    );

    f_state[i] = elems[0].toTensor();
    l_state[i] = elems[1].toTensor();
    b_state[i] = elems[2].toTensor();

    if (i == num_layers - 1) {
        top_outputs[s] = f_state[i];
    }

    cuda_ctx_.mark_layer_done(i);
}

std::pair<torch::Tensor, std::vector<torch::Tensor>> Router::forward(
    const torch::Tensor& x,
    int64_t seq_dim,
    bool keepdim
) {
    TORCH_CHECK(!layers_.empty(), "No layers set on C++ Router. Call set_layers first.");

    const int64_t num_layers = static_cast<int64_t>(layers_.size());
    const int64_t ndim = x.dim();
    if (seq_dim < 0) {
        seq_dim += ndim;
    }
    TORCH_CHECK(seq_dim >= 0 && seq_dim < ndim, "seq_dim is out of range for input tensor.");

    const int64_t seq_len = x.size(seq_dim);
    TORCH_CHECK(seq_len > 0, "Input sequence length along seq_dim must be greater than 0.");

    const int64_t total_ticks = 2 * seq_len + num_layers - 2;
    ensure_tick_cache(total_ticks);

    std::vector<torch::Tensor> f_state(num_layers);
    std::vector<torch::Tensor> l_state(num_layers);
    std::vector<torch::Tensor> b_state(num_layers);
    std::vector<torch::Tensor> top_outputs(seq_len);

    cuda_ctx_.begin_pass(x, num_layers);

    if (!pool_ || num_layers == 1) {
        // Serial fallback for 1-layer stacks or shared-weight modules.
        for (int64_t t = 0; t < total_ticks; ++t) {
            for (int64_t i = 0; i < num_layers; ++i) {
                if (t < i || ((t - i) % 2 != 0)) {
                    continue;
                }
                const int64_t s = (t - i) / 2;
                if (s >= seq_len) {
                    continue;
                }
                run_layer_step(
                    i, s, num_layers, seq_dim, keepdim, x,
                    f_state, l_state, b_state, top_outputs
                );
            }
        }
    } else {
        // Capture caller's thread-local PyTorch modes so background workers match them.
        const bool grad_enabled = torch::GradMode::is_enabled();
        const bool inference_mode = c10::InferenceMode::is_enabled();

        // Initialize atomic dependency counters for each (layer, token) node in the DAG.
        const int64_t total_tasks = num_layers * seq_len;
        auto deps = std::make_unique<std::atomic<int>[]>(total_tasks);
        for (int64_t i = 0; i < num_layers; ++i) {
            for (int64_t s = 0; s < seq_len; ++s) {
                int count = 0;
                if (i > 0) ++count;                       // Needs (i - 1, s)
                if (i + 1 < num_layers && s > 0) ++count; // Needs (i + 1, s - 1)
                deps[i * seq_len + s].store(count, std::memory_order_relaxed);
            }
        }

        std::atomic<bool> failed{false};

        // Self-enqueuing worker lambda: runs (i, s), then pushes newly ready neighbors.
        std::function<void(int64_t, int64_t)> schedule_task;
        schedule_task = [&](int64_t i, int64_t s) {
            const size_t worker_id = static_cast<size_t>(i / 2);
            pool_->enqueue_on(worker_id, [&, i, s]() {
                if (failed.load(std::memory_order_acquire)) {
                    return;
                }
                try {
                    c10::InferenceMode infer_guard(inference_mode);
                    torch::AutoGradMode grad_guard(grad_enabled);

                    run_layer_step(
                        i, s, num_layers, seq_dim, keepdim, x,
                        f_state, l_state, b_state, top_outputs
                    );
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    throw;
                }

                // Unlock layer above on the same token: (i + 1, s)
                if (i + 1 < num_layers) {
                    const int64_t next_idx = (i + 1) * seq_len + s;
                    if (deps[next_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        schedule_task(i + 1, s);
                    }
                }
                // Unlock layer below on the next token: (i - 1, s + 1)
                if (i > 0 && s + 1 < seq_len) {
                    const int64_t next_idx = (i - 1) * seq_len + (s + 1);
                    if (deps[next_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        schedule_task(i - 1, s + 1);
                    }
                }
            });
        };

        schedule_task(0, 0);
        pool_->wait_all();
    }

    cuda_ctx_.end_pass(top_outputs, l_state);

    torch::Tensor sequence_out = keepdim
        ? torch::cat(top_outputs, seq_dim)
        : torch::stack(top_outputs, seq_dim);

    return {sequence_out, l_state};
}

} // namespace flb_router