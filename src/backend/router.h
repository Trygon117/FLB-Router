#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include <torch/extension.h>
#include <torch/script.h>

#include "convergence.h"
#include "pass_state.h"
#include "stream_manager.h"
#include "thread_pool.h"

namespace flb_router {

// Returns (sequence_out, final_laterals, final_backwards, final_custom_vars).
using ForwardResult = std::tuple<
    torch::Tensor,
    std::vector<torch::Tensor>,
    std::vector<torch::Tensor>,
    std::vector<std::vector<torch::Tensor>>
>;

class Router {
public:
    explicit Router(bool debug = false);

    void set_layers(const std::vector<torch::jit::Module>& layers);

    ForwardResult forward(
        const torch::Tensor& x,
        int64_t seq_dim = 1,
        bool keepdim = true,
        const std::vector<torch::Tensor>& init_laterals = {},
        const std::vector<torch::Tensor>& init_backwards = {},
        const std::vector<std::vector<torch::Tensor>>& init_vars = {},
        const std::vector<torch::Tensor>& var_zeros = {},
        int64_t max_iters = 1,
        double converge_fraction = 1.0,
        bool stack_forwards = false,
        bool stack_laterals = false,
        bool stack_backwards = false,
        const torch::Tensor& stack_zero = torch::Tensor()
    );

    const std::vector<int64_t>& last_iters() const { return last_iters_; }
    int64_t last_ticks() const { return last_ticks_; }

private:
    int64_t validate_forward_args(
        const torch::Tensor& x,
        int64_t seq_dim,
        const RunConfig& config,
        const InitialState& init_state,
        int64_t max_iters,
        double converge_fraction
    ) const;

    void run_layer_step(
        int64_t layer,
        int64_t pass,
        int64_t token_idx,
        const RunConfig& config,
        const InitialState& init_state,
        bool wait_bwd_above,
        bool require_converged,
        bool clear_prev_on_top,
        const torch::Tensor& layer0_input,
        std::vector<PassState>& passes
    );

    void run_single_pass_sequence(
        const torch::Tensor& x,
        int64_t seq_dim,
        bool keepdim,
        const RunConfig& config,
        const InitialState& init_state,
        std::vector<torch::Tensor>& top_outputs,
        std::vector<torch::Tensor>& final_laterals,
        std::vector<torch::Tensor>& final_backwards,
        std::vector<std::vector<torch::Tensor>>& final_custom
    );

    int64_t run_settling_token(
        int64_t token_idx,
        const RunConfig& config,
        int64_t max_iters,
        bool check_convergence,
        int64_t required_votes,
        const torch::Tensor& token_x,
        std::vector<torch::Tensor>& cur_laterals,
        std::vector<torch::Tensor>& cur_backwards,
        std::vector<std::vector<torch::Tensor>>& cur_vars,
        torch::Tensor& token_out
    );

    bool debug_;
    std::vector<torch::jit::Module> layers_;
    StreamManager streams_;
    ConvergenceTracker convergence_;
    std::unique_ptr<ThreadPool> pool_;
    bool has_shared_layers_ = false;
    std::mutex debug_mutex_;

    std::vector<int64_t> last_iters_;
    int64_t last_ticks_ = 0;
};

} // namespace flb_router