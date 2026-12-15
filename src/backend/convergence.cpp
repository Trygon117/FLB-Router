#include "convergence.h"

#include <algorithm>
#include <cmath>

#ifdef WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace flb_router {

namespace {

// Counts convergence votes directly on the CPU (used only when CUDA streams are inactive).
bool check_cpu_votes(
    const std::vector<torch::Tensor>& conv_flags,
    int64_t required_votes
) {
    // Disables Autograd for this scope so convergence checks never enter the backward graph.
    torch::NoGradGuard no_grad;
    int64_t votes = 0;
    for (const auto& flag : conv_flags) {
        // Casts the 1-element tensor to bool and reads its scalar value on the CPU.
        if (flag.to(torch::kBool).item<bool>()) {
            ++votes;
        }
    }
    return votes >= required_votes;
}

} // namespace

int64_t ConvergenceTracker::compute_required_votes(
    double converge_fraction,
    int64_t num_layers
) {
    if (converge_fraction <= 0.0) {
        // Returning num_layers + 1 makes convergence impossible, effectively disabling early halt.
        return num_layers + 1;
    }
    const double exact = converge_fraction * static_cast<double>(num_layers);
    // Rounds up to a whole vote count (1e-9 avoids float rounding glitches) with a minimum of 1.
    return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(exact - 1e-9)));
}

void ConvergenceTracker::prepare(int64_t max_iters, const StreamManager& streams) {
#ifdef WITH_CUDA
    // Skips GPU allocation on CPU runs or when settling is disabled (max_iters <= 1).
    if (!streams.is_active() || max_iters <= 1) {
        return;
    }

    // Reads the active GPU ID from StreamManager and binds this scope to that GPU.
    const auto dev_idx = streams.device_index();
    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, dev_idx));

    if (cuda_device_ != dev_idx) {
        conv_events_.clear();
        cuda_device_ = dev_idx;
    }

    if (static_cast<int64_t>(conv_events_.size()) < max_iters) {
        conv_events_.clear();
        conv_events_.reserve(max_iters);
        for (int64_t pass = 0; pass < max_iters; ++pass) {
            // Constructs one reusable CUDAEvent marker per pass to track async copy completion.
            conv_events_.emplace_back();
        }
    }

    if (!conv_host_buf_.defined() || conv_host_buf_.size(0) < max_iters) {
        // Allocates page-locked (pinned) CPU RAM so the GPU can copy 1 byte asynchronously.
        auto host_opts = torch::TensorOptions()
            .dtype(torch::kBool)
            .device(torch::kCPU)
            .pinned_memory(true);
        conv_host_buf_ = torch::zeros({max_iters}, host_opts);
    }
#else
    (void)max_iters;
    (void)streams;
#endif
}

void ConvergenceTracker::begin_token(
    int64_t max_iters,
    bool check_convergence,
    int64_t required_votes
) {
    enabled_ = check_convergence;
    max_iters_ = max_iters;
    required_votes_ = required_votes;
    // Resets atomic caps before worker threads start (relaxed ordering is safe with no concurrent readers).
    pass_limit_.store(max_iters, std::memory_order_relaxed);
    top_completed_.store(-1, std::memory_order_relaxed);
    // Fills the CPU fallback status array with -1 (pending) for every pass.
    cpu_results_.assign(static_cast<size_t>(max_iters), -1);
    next_to_check_ = 0;
    next_to_clear_ = 0;
    first_converged_ = -1;
}

bool ConvergenceTracker::check_serial_pass(
    int64_t pass,
    int64_t top_layer,
    const std::vector<torch::Tensor>& conv_flags,
    const StreamManager& streams
) {
    if (!enabled_) {
        return false;
    }
    if (streams.is_active()) {
        // Queues the GPU vote reduction + async copy, then blocks the CPU until it lands.
        record_gpu_check(pass, top_layer, conv_flags, streams);
        return sync_gpu_result(pass, streams);
    }
    // CPU-only fallback that counts votes directly on the host.
    return check_cpu_votes(conv_flags, required_votes_);
}

void ConvergenceTracker::on_top_layer_done(
    int64_t pass,
    int64_t top_layer,
    const std::vector<torch::Tensor>& conv_flags,
    const StreamManager& streams
) {
    if (enabled_) {
        if (streams.is_active()) {
            // Queues GPU vote math, 1-byte async copy to pinned RAM, and records conv_events_[pass].
            record_gpu_check(pass, top_layer, conv_flags, streams);
        } else {
            // Evaluates votes immediately on CPU and stores 1 (converged) or 0 (not converged).
            cpu_results_[pass] = check_cpu_votes(conv_flags, required_votes_) ? 1 : 0;
        }
    }
    // Publishes that this pass finished at the top layer (release ensures the check above is visible).
    top_completed_.store(pass, std::memory_order_release);
}

void ConvergenceTracker::poll_and_reclaim(
    int64_t layer,
    int64_t top_layer,
    const StreamManager& streams,
    std::vector<PassState>& passes
) {
    // Prepares a lock without acquiring it yet so only the top layer blocks while others skip if busy.
    std::unique_lock<std::mutex> lock(state_mutex_, std::defer_lock);
    if (layer == top_layer) {
        lock.lock();
    } else if (!lock.try_lock()) {
        return;
    }

    // Reads the latest finished pass (acquire pairs with on_top_layer_done's release store).
    const int64_t completed = top_completed_.load(std::memory_order_acquire);

    if (enabled_ && first_converged_ == -1) {
        while (next_to_check_ <= completed) {
            // Checks conv_events_[pass].query() without blocking (-1 pending, 0 false, 1 true).
            const int status = streams.is_active()
                ? poll_gpu_result(next_to_check_, streams)
                : static_cast<int>(cpu_results_[next_to_check_]);
            if (status < 0) {
                break;
            }
            if (status == 1) {
                first_converged_ = next_to_check_;
                // Lowers the atomic cap watched by run_wavefront_dag so speculative passes stop launching.
                pass_limit_.store(next_to_check_ + 1, std::memory_order_release);
                break;
            }
            ++next_to_check_;
        }
    }

    // Reclaim pass p only after pass p + 1 finished at the top layer
    // AND (when checking convergence) pass p is confirmed NOT converged.
    if (first_converged_ == -1) {
        const int64_t clear_limit = enabled_ ? next_to_check_ : (max_iters_ - 1);
        while (next_to_clear_ < clear_limit && next_to_clear_ + 1 <= completed) {
            // Drops all stored tensors for this confirmed non-converged pass to keep VRAM bounded.
            passes[next_to_clear_].clear();
            ++next_to_clear_;
        }
    }
}

int64_t ConvergenceTracker::finalize_token(const StreamManager& streams) {
    if (enabled_ && first_converged_ == -1) {
        // Reads the last pass that reached the top layer before the DAG exited.
        const int64_t completed = top_completed_.load(std::memory_order_acquire);
        for (int64_t pass = next_to_check_; pass <= completed; ++pass) {
            // Waits on any still-in-flight GPU copy in order so we pick the earliest converged pass.
            const bool converged = streams.is_active()
                ? sync_gpu_result(pass, streams)
                : (cpu_results_[pass] == 1);
            if (converged) {
                first_converged_ = pass;
                break;
            }
        }
    }
    // Returns the earliest converged pass, or the final pass if nothing converged.
    return (first_converged_ >= 0) ? first_converged_ : (max_iters_ - 1);
}

void ConvergenceTracker::record_gpu_check(
    int64_t pass,
    int64_t top_layer,
    const std::vector<torch::Tensor>& conv_flags,
    const StreamManager& streams
) {
#ifdef WITH_CUDA
    if (!streams.is_active()) {
        return;
    }

    // Keeps vote reduction math out of the Autograd graph.
    torch::NoGradGuard no_grad;
    // Binds this scope to the target GPU and switches onto the top layer's CUDA stream.
    const auto device = c10::Device(c10::kCUDA, streams.device_index());
    c10::cuda::CUDAGuard device_guard(device);
    const int64_t top_stream_idx = top_layer / 2;
    const auto& top_stream = streams.stream_for_layer(top_layer);
    c10::cuda::CUDAStreamGuard stream_guard(top_stream);

    std::vector<torch::Tensor> normalized;
    normalized.reserve(conv_flags.size());
    for (size_t layer = 0; layer < conv_flags.size(); ++layer) {
        torch::Tensor flag = conv_flags[layer];
        if (flag.is_cuda() && static_cast<int64_t>(layer / 2) != top_stream_idx) {
            // Tells PyTorch's allocator to keep this lower layer's flag alive until top_stream reads it.
            flag.record_stream(top_stream.unwrap());
        }
        if (flag.device() != device) {
            // Moves any CPU-resident flag onto the GPU asynchronously.
            flag = flag.to(device, /*non_blocking=*/true);
        }
        // Normalizes the flag to a 0D boolean scalar so all flags can be stacked cleanly.
        normalized.push_back(flag.to(torch::kBool).reshape({}));
    }

    // Stacks all layer flags into a 1D tensor and sums how many layers voted true on the GPU.
    torch::Tensor votes = torch::stack(normalized).sum();
    // Computes (votes >= required_votes_) as a single boolean tensor on the GPU.
    torch::Tensor reached = votes.ge(required_votes_);
    // Starts an async 1-byte DMA transfer from GPU into pinned host memory (no CPU stall).
    conv_host_buf_[pass].copy_(reached, /*non_blocking=*/true);
    // Drops a GPU event marker right after the copy so the CPU can check when the byte has landed.
    conv_events_[pass].record(top_stream);
#else
    (void)pass;
    (void)top_layer;
    (void)conv_flags;
    (void)streams;
#endif
}

int ConvergenceTracker::poll_gpu_result(int64_t pass, const StreamManager& streams) {
#ifdef WITH_CUDA
    if (!streams.is_active()) {
        return -1;
    }
    // Sets the active GPU before querying the event.
    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, streams.device_index()));
    // Non-blocking check returning false if the GPU has not finished the async copy yet.
    if (!conv_events_[pass].query()) {
        return -1;
    }
    // Reads the 1-byte bool straight out of pinned CPU RAM once the event has completed.
    return conv_host_buf_.data_ptr<bool>()[pass] ? 1 : 0;
#else
    (void)pass;
    (void)streams;
    return -1;
#endif
}

bool ConvergenceTracker::sync_gpu_result(int64_t pass, const StreamManager& streams) {
#ifdef WITH_CUDA
    if (!streams.is_active()) {
        return false;
    }
    // Sets the active GPU before waiting on the event.
    c10::cuda::CUDAGuard device_guard(c10::Device(c10::kCUDA, streams.device_index()));
    // Blocks this CPU thread until the GPU finishes the async copy for this pass.
    conv_events_[pass].synchronize();
    // Reads the 1-byte bool directly from pinned CPU RAM now that the copy is guaranteed complete.
    return conv_host_buf_.data_ptr<bool>()[pass];
#else
    (void)pass;
    (void)streams;
    return false;
#endif
}

} // namespace flb_router