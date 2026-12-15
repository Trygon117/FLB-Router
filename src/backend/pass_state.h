#pragma once

#include <cstdint>
#include <vector>

#include <torch/extension.h>
#include <torch/script.h>

namespace flb_router {

struct StackConfig {
    bool forwards = false;
    bool laterals = false;
    bool backwards = false;
    torch::Tensor zero;
};

// Read-only configuration shared across all layers and passes in one forward() call.
struct RunConfig {
    int64_t num_layers = 0;
    int64_t num_vars = 0;
    StackConfig stack;
    const std::vector<torch::Tensor>& var_zeros; // This is a a reference to a zero copy so we dont need to allocate new memory for empty tensors
};

// Non-owning view of the starting recurrent states for a sequence or settling token.
struct InitialState {
    const std::vector<torch::Tensor>& laterals;
    const std::vector<torch::Tensor>& backwards;
    const std::vector<std::vector<torch::Tensor>>& vars;
};

// Holds every layer's outputs for a single wavefront pass.
struct PassState {
    std::vector<torch::Tensor> forwards;
    std::vector<torch::Tensor> laterals;
    std::vector<torch::Tensor> backwards;
    std::vector<std::vector<torch::Tensor>> custom; // [num_vars][num_layers]
    std::vector<torch::Tensor> converged;           // [num_layers] when max_iters > 1
    torch::Tensor input_token;                      // Raw token input for stack_forwards
    torch::Tensor top_out;

    void init(int64_t num_layers, int64_t num_vars, bool track_converged) {
        forwards.resize(num_layers);
        laterals.resize(num_layers);
        backwards.resize(num_layers);
        custom.assign(num_vars, std::vector<torch::Tensor>(num_layers));
        if (track_converged) {
            converged.resize(num_layers);
        } else {
            converged.clear();
        }
        input_token = torch::Tensor();
        top_out = torch::Tensor();
    }

    void clear(bool keep_top_out = false) {
        forwards.clear();
        laterals.clear();
        backwards.clear();
        custom.clear();
        converged.clear();
        input_token = torch::Tensor();
        if (!keep_top_out) {
            top_out = torch::Tensor();
        }
    }
};

// Destination-indexed forward list: slot 0 holds raw input, slots 1..layer hold
// lower layer outputs from this pass, and upper slots (> layer) are zeroed.
inline c10::List<torch::Tensor> pack_forward_stream(
    int64_t layer,
    int64_t pass,
    const RunConfig& config,
    const std::vector<PassState>& passes
) {
    c10::List<torch::Tensor> list;
    list.reserve(config.num_layers);
    for (int64_t slot = 0; slot < config.num_layers; ++slot) {
        if (slot == 0) {
            list.push_back(passes[pass].input_token);
        } else if (slot <= layer) {
            list.push_back(passes[pass].forwards[slot - 1]);
        } else {
            list.push_back(config.stack.zero);
        }
    }
    return list;
}

// Destination-indexed lateral list: slots < layer hold current-pass lower laterals,
// slot == layer holds this layer's incoming lateral, and upper slots are zeroed.
inline c10::List<torch::Tensor> pack_lateral_stream(
    int64_t layer,
    int64_t pass,
    const RunConfig& config,
    const torch::Tensor& lat_in,
    const std::vector<PassState>& passes
) {
    c10::List<torch::Tensor> list;
    list.reserve(config.num_layers);
    for (int64_t slot = 0; slot < config.num_layers; ++slot) {
        if (slot < layer) {
            list.push_back(passes[pass].laterals[slot]);
        } else if (slot == layer) {
            list.push_back(lat_in);
        } else {
            list.push_back(config.stack.zero);
        }
    }
    return list;
}

// Destination-indexed backward list: slots < layer - 1 hold current-pass lower backwards,
// slot == layer - 1 holds this layer's previous backward, slot == layer holds bwd_in,
// and upper slots are zeroed.
inline c10::List<torch::Tensor> pack_backward_stream(
    int64_t layer,
    int64_t pass,
    const RunConfig& config,
    const InitialState& init_state,
    const torch::Tensor& fwd_in,
    const torch::Tensor& bwd_in,
    const std::vector<PassState>& passes
) {
    c10::List<torch::Tensor> list;
    list.reserve(config.num_layers);
    for (int64_t slot = 0; slot < config.num_layers; ++slot) {
        if (slot < layer - 1) {
            list.push_back(passes[pass].backwards[slot + 1]);
        } else if (slot == layer - 1) {
            if (pass > 0) {
                list.push_back(passes[pass - 1].backwards[layer]);
            } else if (!init_state.backwards.empty() && init_state.backwards[layer].defined()) {
                list.push_back(init_state.backwards[layer]);
            } else {
                list.push_back(torch::zeros_like(fwd_in));
            }
        } else if (slot == layer) {
            list.push_back(bwd_in);
        } else {
            list.push_back(config.stack.zero);
        }
    }
    return list;
}

// Masked custom variable list: slots < layer expose current-pass upward reads,
// slot == layer holds this layer's previous value, and upper slots are zeroed.
inline c10::List<torch::Tensor> pack_custom_var(
    int64_t var_idx,
    int64_t layer,
    int64_t pass,
    const RunConfig& config,
    const InitialState& init_state,
    const std::vector<PassState>& passes
) {
    c10::List<torch::Tensor> list;
    list.reserve(config.num_layers);
    for (int64_t slot = 0; slot < config.num_layers; ++slot) {
        if (slot < layer) {
            list.push_back(passes[pass].custom[var_idx][slot]);
        } else if (slot == layer) {
            if (pass == 0) {
                const auto& initial = init_state.vars[var_idx][layer];
                list.push_back(initial.defined() ? initial : config.var_zeros[var_idx]);
            } else {
                list.push_back(passes[pass - 1].custom[var_idx][layer]);
            }
        } else {
            list.push_back(config.var_zeros[var_idx]);
        }
    }
    return list;
}

// Packs (fwd, lat, bwd, idx, tick, *custom) for layer on pass.
// Must run inside StreamManager::LayerGuard so zeros_like lands on the layer's stream.
inline std::vector<torch::jit::IValue> build_layer_inputs(
    int64_t layer,
    int64_t pass,
    int64_t tick,
    const RunConfig& config,
    const InitialState& init_state,
    const torch::Tensor& fwd_in,
    const torch::Tensor& bwd_above,
    const std::vector<PassState>& passes
) {
    torch::Tensor lat_in;
    if (pass == 0) {
        lat_in = (!init_state.laterals.empty() && init_state.laterals[layer].defined())
            ? init_state.laterals[layer]
            : torch::zeros_like(fwd_in);
    } else {
        lat_in = passes[pass - 1].laterals[layer];
    }

    torch::Tensor bwd_in;
    if (layer == config.num_layers - 1) {
        bwd_in = torch::zeros_like(fwd_in);
    } else if (bwd_above.defined()) {
        bwd_in = bwd_above;
    } else {
        bwd_in = torch::zeros_like(fwd_in);
    }

    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(static_cast<size_t>(5 + config.num_vars));

    if (config.stack.forwards) {
        inputs.emplace_back(pack_forward_stream(layer, pass, config, passes));
    } else {
        inputs.emplace_back(fwd_in);
    }

    if (config.stack.laterals) {
        inputs.emplace_back(pack_lateral_stream(layer, pass, config, lat_in, passes));
    } else {
        inputs.emplace_back(lat_in);
    }

    if (config.stack.backwards) {
        inputs.emplace_back(
            pack_backward_stream(layer, pass, config, init_state, fwd_in, bwd_in, passes)
        );
    } else {
        inputs.emplace_back(bwd_in);
    }

    inputs.emplace_back(layer);
    inputs.emplace_back(tick);

    for (int64_t var_idx = 0; var_idx < config.num_vars; ++var_idx) {
        inputs.emplace_back(pack_custom_var(var_idx, layer, pass, config, init_state, passes));
    }

    return inputs;
}

// Validates the returned tuple from layer and writes outputs into pass_state.
inline void unpack_layer_outputs(
    int64_t layer,
    int64_t num_vars,
    bool require_converged,
    const torch::jit::IValue& output_iv,
    PassState& pass_state
) {
    const size_t expected_base = static_cast<size_t>(3 + num_vars);
    const size_t expected_with_conv = static_cast<size_t>(4 + num_vars);
    TORCH_CHECK(output_iv.isTuple(), "Layer ", layer, " must return a tuple of tensors.");
    const auto& elems = output_iv.toTuple()->elements();

    bool has_conv = false;
    if (require_converged) {
        TORCH_CHECK(
            elems.size() == expected_with_conv,
            "Layer ", layer, " returned ", elems.size(), " outputs, expected ", expected_with_conv,
            " (forward, lateral, backward, converged, *custom) when max_iters > 1."
        );
        has_conv = true;
    } else {
        TORCH_CHECK(
            elems.size() == expected_base || elems.size() == expected_with_conv,
            "Layer ", layer, " returned ", elems.size(), " outputs, expected ", expected_base,
            " (or ", expected_with_conv, " with converged flag)."
        );
        has_conv = (elems.size() == expected_with_conv);
    }

    pass_state.forwards[layer] = elems[0].toTensor();
    pass_state.laterals[layer] = elems[1].toTensor();
    pass_state.backwards[layer] = elems[2].toTensor();

    if (require_converged) {
        torch::Tensor conv_tensor = elems[3].toTensor();
        TORCH_CHECK(
            conv_tensor.numel() == 1,
            "Layer ", layer, " converged flag must be a single-element (0D) tensor, got ",
            conv_tensor.numel(), " elements."
        );
        pass_state.converged[layer] = std::move(conv_tensor);
    }

    const size_t custom_offset = has_conv ? 4 : 3;
    for (int64_t var_idx = 0; var_idx < num_vars; ++var_idx) {
        pass_state.custom[var_idx][layer] = elems[custom_offset + var_idx].toTensor();
    }
}

} // namespace flb_router