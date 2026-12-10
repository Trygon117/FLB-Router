#include "router.h"
#include "wavefront.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <thread>
#include <unordered_set>

namespace flb_router {

namespace {

torch::Tensor slice_token(const torch::Tensor& x, int64_t seq_dim, int64_t step, bool keepdim) {
    return keepdim ? x.narrow(seq_dim, step, 1) : x.select(seq_dim, step);
}

} // namespace

Router::Router(bool debug) : debug_(debug) {}

void Router::set_layers(const std::vector<torch::jit::Module>& layers) {
    TORCH_CHECK(!layers.empty(), "FlbRouter requires at least one layer.");
    layers_ = layers;

    // Detect if any two depths share the exact same TorchScript module pointer.
    std::unordered_set<const void*> seen_modules;
    has_shared_layers_ = false;
    for (const auto& layer : layers_) {
        const void* ptr = layer._ivalue().get();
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

int64_t Router::validate_forward_args(
    const torch::Tensor& x,
    int64_t seq_dim,
    const RunConfig& config,
    const InitialState& init_state,
    int64_t max_iters,
    double converge_fraction
) const {
    TORCH_CHECK(!layers_.empty(), "No layers set on C++ Router. Call set_layers first.");

    const int64_t ndim = x.dim();
    if (seq_dim < 0) {
        seq_dim += ndim;
    }
    TORCH_CHECK(seq_dim >= 0 && seq_dim < ndim, "seq_dim is out of range for input tensor.");
    TORCH_CHECK(x.size(seq_dim) > 0, "Input sequence length along seq_dim must be greater than 0.");
    TORCH_CHECK(max_iters >= 1, "max_iters must be at least 1.");
    TORCH_CHECK(
        converge_fraction >= 0.0 && converge_fraction <= 1.0,
        "converge_fraction must be between 0.0 and 1.0."
    );

    if (config.stack.forwards || config.stack.laterals || config.stack.backwards) {
        TORCH_CHECK(
            config.stack.zero.defined(),
            "stack_zero must be a defined tensor when any stack_* option is enabled."
        );
    }

    if (!init_state.laterals.empty()) {
        TORCH_CHECK(
            static_cast<int64_t>(init_state.laterals.size()) == config.num_layers,
            "init_laterals must have length ", config.num_layers, "."
        );
    }
    if (!init_state.backwards.empty()) {
        TORCH_CHECK(
            static_cast<int64_t>(init_state.backwards.size()) == config.num_layers,
            "init_backwards must have length ", config.num_layers, "."
        );
    }

    TORCH_CHECK(
        static_cast<int64_t>(config.var_zeros.size()) == config.num_vars,
        "var_zeros must have the same length as init_vars."
    );
    for (int64_t var_idx = 0; var_idx < config.num_vars; ++var_idx) {
        TORCH_CHECK(
            static_cast<int64_t>(init_state.vars[var_idx].size()) == config.num_layers,
            "Each entry in init_vars must have length ", config.num_layers, "."
        );
        TORCH_CHECK(
            config.var_zeros[var_idx].defined(),
            "Each entry in var_zeros must be a defined tensor."
        );
    }

    return seq_dim;
}

void Router::run_layer_step(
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
) {
    const int64_t tick = layer + 2 * pass;
    if (debug_) {
        std::lock_guard<std::mutex> lock(debug_mutex_);
        if (require_converged) {
            std::cout << "[FlbRouter | Token " << token_idx << " | Tick " << tick
                      << "] L" << layer << "(iter=" << pass << ")" << std::endl;
        } else {
            std::cout << "[FlbRouter | Tick " << tick << "] L" << layer
                      << "(s=" << pass << ")" << std::endl;
        }
    }

    torch::Tensor bwd_above;
    if (layer + 1 < config.num_layers) {
        if (pass > 0) {
            bwd_above = passes[pass - 1].backwards[layer + 1];
        } else if (!init_state.backwards.empty() && init_state.backwards[layer + 1].defined()) {
            bwd_above = init_state.backwards[layer + 1];
        }
    }

    // Bind this worker to the layer's GPU device/stream and sync cross-stream reads
    // before allocating any zeros_like tensors or launching layer ops.
    StreamManager::LayerGuard guard(
        streams_, layer, wait_bwd_above, config, passes[pass], bwd_above
    );

    if (layer == 0 && config.stack.forwards) {
        passes[pass].input_token = layer0_input;
    }

    const torch::Tensor& fwd_in = (layer == 0) ? layer0_input : passes[pass].forwards[layer - 1];
    auto inputs = build_layer_inputs(
        layer, pass, tick, config, init_state, fwd_in, bwd_above, passes
    );

    auto output_iv = layers_[layer].forward(inputs);
    unpack_layer_outputs(layer, config.num_vars, require_converged, output_iv, passes[pass]);

    streams_.mark_layer_done(layer);

    if (layer == config.num_layers - 1) {
        passes[pass].top_out = passes[pass].forwards[layer];
        passes[pass].forwards.clear();
        passes[pass].input_token = torch::Tensor();
        if (clear_prev_on_top && pass > 0) {
            passes[pass - 1].clear(/*keep_top_out=*/true);
        }
    }
}

void Router::run_single_pass_sequence(
    const torch::Tensor& x,
    int64_t seq_dim,
    bool keepdim,
    const RunConfig& config,
    const InitialState& init_state,
    std::vector<torch::Tensor>& top_outputs,
    std::vector<torch::Tensor>& final_laterals,
    std::vector<torch::Tensor>& final_backwards,
    std::vector<std::vector<torch::Tensor>>& final_custom
) {
    const int64_t seq_len = x.size(seq_dim);
    std::vector<PassState> passes(seq_len);
    for (int64_t step = 0; step < seq_len; ++step) {
        passes[step].init(config.num_layers, config.num_vars, /*track_converged=*/false);
    }

    auto run_node = [&](int64_t layer, int64_t step) {
        torch::Tensor token_x = (layer == 0)
            ? slice_token(x, seq_dim, step, keepdim)
            : torch::Tensor();
        run_layer_step(
            layer, step, step, config, init_state,
            /*wait_bwd_above=*/step > 0,
            /*require_converged=*/false,
            /*clear_prev_on_top=*/true,
            token_x, passes
        );
    };

    if (!pool_ || config.num_layers == 1) {
        run_wavefront_serial_ticks(config.num_layers, seq_len, run_node);
    } else {
        std::atomic<int64_t> fixed_limit{seq_len};
        run_wavefront_dag(
            *pool_, config.num_layers, seq_len, fixed_limit, run_node,
            [](int64_t, int64_t) {}
        );
    }

    for (int64_t step = 0; step < seq_len; ++step) {
        top_outputs[step] = std::move(passes[step].top_out);
    }
    auto& last_pass = passes[seq_len - 1];
    final_laterals = std::move(last_pass.laterals);
    final_backwards = std::move(last_pass.backwards);
    final_custom = std::move(last_pass.custom);

    last_iters_.assign(static_cast<size_t>(seq_len), 1);
    last_ticks_ = 2 * seq_len + config.num_layers - 2;
}

int64_t Router::run_settling_token(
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
) {
    const int64_t top_layer = config.num_layers - 1;
    InitialState init_state{cur_laterals, cur_backwards, cur_vars};

    std::vector<PassState> passes(max_iters);
    for (int64_t pass = 0; pass < max_iters; ++pass) {
        passes[pass].init(config.num_layers, config.num_vars, /*track_converged=*/true);
    }

    convergence_.begin_token(max_iters, check_convergence, required_votes);
    int64_t best_pass = max_iters - 1;

    if (!pool_ || config.num_layers == 1) {
        run_wavefront_serial_passes(
            config.num_layers,
            max_iters,
            [&](int64_t layer, int64_t pass) {
                run_layer_step(
                    layer, pass, token_idx, config, init_state,
                    /*wait_bwd_above=*/(pass > 0 || token_idx > 0),
                    /*require_converged=*/true,
                    /*clear_prev_on_top=*/false,
                    token_x, passes
                );
            },
            [&](int64_t pass) -> bool {
                if (convergence_.check_serial_pass(
                        pass, top_layer, passes[pass].converged, streams_
                    )) {
                    best_pass = pass;
                    return true;
                }
                if (pass > 0) {
                    passes[pass - 1].clear();
                }
                return false;
            }
        );
    } else {
        run_wavefront_dag(
            *pool_,
            config.num_layers,
            max_iters,
            convergence_.pass_limit(),
            [&](int64_t layer, int64_t pass) {
                run_layer_step(
                    layer, pass, token_idx, config, init_state,
                    /*wait_bwd_above=*/(pass > 0 || token_idx > 0),
                    /*require_converged=*/true,
                    /*clear_prev_on_top=*/false,
                    token_x, passes
                );
                if (layer == top_layer) {
                    convergence_.on_top_layer_done(
                        pass, top_layer, passes[pass].converged, streams_
                    );
                }
            },
            [&](int64_t layer, int64_t) {
                convergence_.poll_and_reclaim(layer, top_layer, streams_, passes);
            }
        );
        best_pass = convergence_.finalize_token(streams_);
    }

    // Roll back to best_pass; speculative passes > best_pass drop when passes destructs.
    auto& chosen = passes[best_pass];
    token_out = std::move(chosen.top_out);
    cur_laterals = std::move(chosen.laterals);
    cur_backwards = std::move(chosen.backwards);
    cur_vars = std::move(chosen.custom);

    return best_pass + 1;
}

ForwardResult Router::forward(
    const torch::Tensor& x,
    int64_t seq_dim,
    bool keepdim,
    const std::vector<torch::Tensor>& init_laterals,
    const std::vector<torch::Tensor>& init_backwards,
    const std::vector<std::vector<torch::Tensor>>& init_vars,
    const std::vector<torch::Tensor>& var_zeros,
    int64_t max_iters,
    double converge_fraction,
    bool stack_forwards,
    bool stack_laterals,
    bool stack_backwards,
    const torch::Tensor& stack_zero
) {
    RunConfig config{
        static_cast<int64_t>(layers_.size()),
        static_cast<int64_t>(init_vars.size()),
        StackConfig{stack_forwards, stack_laterals, stack_backwards, stack_zero},
        var_zeros
    };
    InitialState init_state{init_laterals, init_backwards, init_vars};

    seq_dim = validate_forward_args(
        x, seq_dim, config, init_state, max_iters, converge_fraction
    );
    const int64_t seq_len = x.size(seq_dim);

    streams_.begin_pass(x, config, init_state);

    std::vector<torch::Tensor> top_outputs(seq_len);
    std::vector<torch::Tensor> final_laterals;
    std::vector<torch::Tensor> final_backwards;
    std::vector<std::vector<torch::Tensor>> final_custom;

    if (max_iters == 1) {
        run_single_pass_sequence(
            x, seq_dim, keepdim, config, init_state,
            top_outputs, final_laterals, final_backwards, final_custom
        );
    } else {
        const bool check_convergence = (converge_fraction > 0.0);
        const int64_t required_votes = ConvergenceTracker::compute_required_votes(
            converge_fraction, config.num_layers
        );
        if (check_convergence) {
            convergence_.prepare(max_iters, streams_);
        }

        std::vector<torch::Tensor> cur_laterals = init_laterals;
        std::vector<torch::Tensor> cur_backwards = init_backwards;
        std::vector<std::vector<torch::Tensor>> cur_vars = init_vars;

        last_iters_.clear();
        last_iters_.reserve(static_cast<size_t>(seq_len));
        int64_t total_ticks = 0;

        for (int64_t step = 0; step < seq_len; ++step) {
            torch::Tensor token_x = slice_token(x, seq_dim, step, keepdim);
            const int64_t iters_used = run_settling_token(
                step, config, max_iters, check_convergence, required_votes,
                token_x, cur_laterals, cur_backwards, cur_vars, top_outputs[step]
            );
            last_iters_.push_back(iters_used);
            total_ticks += (2 * iters_used + config.num_layers - 2);
        }

        final_laterals = std::move(cur_laterals);
        final_backwards = std::move(cur_backwards);
        final_custom = std::move(cur_vars);
        last_ticks_ = total_ticks;
    }

    streams_.end_pass(top_outputs, final_laterals, final_backwards, final_custom);

    torch::Tensor sequence_out = keepdim
        ? torch::cat(top_outputs, seq_dim)
        : torch::stack(top_outputs, seq_dim);

    return std::make_tuple(
        std::move(sequence_out),
        std::move(final_laterals),
        std::move(final_backwards),
        std::move(final_custom)
    );
}

} // namespace flb_router