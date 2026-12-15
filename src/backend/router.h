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

// Coordinates multi-stream wavefront execution and adaptive early halting across compiled FLB layers.
class Router {
public:
    // Create a router instance with optional per-tick execution logging.
    explicit Router(bool debug = false);

    // Register compiled TorchScript layers, check for shared modules, and size the pinned thread pool.
    void set_layers(const std::vector<torch::jit::Module>& layers);

    // Run the sequence in sequential mode (max_iters == 1) or adaptive settling mode (max_iters > 1)
    // and return top outputs along with the final recurrent states.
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

    // Return iterations used per token and total wavefront ticks from the last forward() call.
    const std::vector<int64_t>& last_iters() const { return last_iters_; }
    int64_t last_ticks() const { return last_ticks_; }

private:
    // Validate forward() inputs and state lengths, returning the normalized seq_dim.
    int64_t validate_forward_args(
        const torch::Tensor& x,
        int64_t seq_dim,
        const RunConfig& config,
        const InitialState& init_state,
        int64_t max_iters,
        double converge_fraction
    ) const;

    // Run one (layer, pass) node on its assigned CUDA stream, sync neighbors, and store outputs.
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

    // Run sequential wavefront mode (max_iters == 1), overlapping tokens across one pass per step.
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

    // Run up to max_iters settling passes for one token with async convergence polling and rollback.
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