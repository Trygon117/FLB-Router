#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

#include <c10/core/InferenceMode.h>
#include <torch/extension.h>

#include "thread_pool.h"

namespace flb_router {

// Serial fallback in wavefront tick order (tick = layer + 2 * pass), used when max_iters == 1.
template <typename NodeFn>
void run_wavefront_serial_ticks(
    int64_t num_layers,
    int64_t num_passes,
    NodeFn&& on_node
) {
    const int64_t total_ticks = 2 * num_passes + num_layers - 2;
    for (int64_t tick = 0; tick < total_ticks; ++tick) {
        for (int64_t layer = 0; layer < num_layers; ++layer) {
            if (tick < layer || ((tick - layer) % 2 != 0)) {
                continue;
            }
            const int64_t pass = (tick - layer) / 2;
            if (pass >= num_passes) {
                continue;
            }
            on_node(layer, pass);
        }
    }
}

// Serial fallback pass-by-pass with early stop, used for settling (max_iters > 1).
// on_pass_end(pass) returns true to halt immediately after that pass.
template <typename NodeFn, typename PassEndFn>
void run_wavefront_serial_passes(
    int64_t num_layers,
    int64_t num_passes,
    NodeFn&& on_node,
    PassEndFn&& on_pass_end
) {
    for (int64_t pass = 0; pass < num_passes; ++pass) {
        for (int64_t layer = 0; layer < num_layers; ++layer) {
            on_node(layer, pass);
        }
        if (on_pass_end(pass)) {
            break;
        }
    }
}

// Barrier-free atomic DAG scheduler pinned to layer-pair workers (worker_id = layer / 2).
// pass_limit can be lowered asynchronously by on_after_node to stop speculative passes.
template <typename NodeFn, typename PostFn>
void run_wavefront_dag(
    ThreadPool& pool,
    int64_t num_layers,
    int64_t num_passes,
    const std::atomic<int64_t>& pass_limit,
    NodeFn&& on_node,
    PostFn&& on_after_node
) {
    const bool grad_enabled = torch::GradMode::is_enabled();
    const bool inference_mode = c10::InferenceMode::is_enabled();

    const int64_t total_nodes = num_layers * num_passes;
    auto deps = std::make_unique<std::atomic<int>[]>(total_nodes);
    for (int64_t layer = 0; layer < num_layers; ++layer) {
        for (int64_t pass = 0; pass < num_passes; ++pass) {
            int dep_count = 0;
            if (layer > 0) ++dep_count;                           // Needs (layer - 1, pass)
            if (layer + 1 < num_layers && pass > 0) ++dep_count;  // Needs (layer + 1, pass - 1)
            deps[layer * num_passes + pass].store(dep_count, std::memory_order_relaxed);
        }
    }

    std::atomic<bool> failed{false};

    std::function<void(int64_t, int64_t)> schedule_node;
    schedule_node = [&](int64_t layer, int64_t pass) {
        const size_t worker_id = static_cast<size_t>(layer / 2);
        pool.enqueue_on(worker_id, [&, layer, pass]() {
            if (failed.load(std::memory_order_acquire) ||
                pass >= pass_limit.load(std::memory_order_acquire)) {
                return;
            }

            try {
                {
                    c10::InferenceMode infer_guard(inference_mode);
                    torch::AutoGradMode grad_guard(grad_enabled);
                    on_node(layer, pass);
                }
                on_after_node(layer, pass);
            } catch (...) {
                failed.store(true, std::memory_order_release);
                throw;
            }

            const int64_t limit = pass_limit.load(std::memory_order_acquire);

            // Unlock the layer above on the same pass: (layer + 1, pass)
            if (layer + 1 < num_layers && pass < limit) {
                const int64_t next_node = (layer + 1) * num_passes + pass;
                if (deps[next_node].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    schedule_node(layer + 1, pass);
                }
            }
            // Unlock the layer below on the next pass: (layer - 1, pass + 1)
            if (layer > 0 && pass + 1 < limit) {
                const int64_t next_node = (layer - 1) * num_passes + (pass + 1);
                if (deps[next_node].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    schedule_node(layer - 1, pass + 1);
                }
            }
        });
    };

    schedule_node(0, 0);
    pool.wait_all();
}

} // namespace flb_router