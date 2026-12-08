#pragma once

#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <torch/extension.h>
#include <torch/script.h>

#include "cuda_context.h"
#include "thread_pool.h"

namespace flb_router {

class Router {
public:
    explicit Router(bool debug = false);

    void set_layers(const std::vector<torch::jit::Module>& layers);

    std::pair<torch::Tensor, std::vector<torch::Tensor>> forward(
        const torch::Tensor& x,
        int64_t seq_dim = 1,
        bool keepdim = true
    );

private:
    void ensure_tick_cache(int64_t total_ticks);

    void run_layer_step(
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
    );

    bool debug_;
    std::vector<torch::jit::Module> layers_;
    std::vector<torch::Tensor> idx_tensors_;
    std::vector<torch::Tensor> tick_tensors_;
    CudaContext cuda_ctx_;
    std::unique_ptr<ThreadPool> pool_;
    bool has_shared_layers_ = false;
    std::mutex debug_mutex_;
};

} // namespace flb_router