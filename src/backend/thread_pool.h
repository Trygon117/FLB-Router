#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace flb_router {

// Persistent pool with one private queue per worker thread.
// Pinning each layer pair to one worker avoids duplicate cuBLAS workspaces across streams.
class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads) {
        const size_t count = std::max<size_t>(1, num_threads);
        workers_.reserve(count);
        for (size_t idx = 0; idx < count; ++idx) {
            auto worker = std::make_unique<Worker>();
            Worker* raw = worker.get();
            worker->thread = std::thread([this, raw] { worker_loop(raw); });
            workers_.push_back(std::move(worker));
        }
    }

    ~ThreadPool() {
        for (auto& worker : workers_) {
            {
                std::lock_guard<std::mutex> lock(worker->mutex);
                worker->stop = true;
            }
            worker->wake_cv.notify_one();
        }
        for (auto& worker : workers_) {
            if (worker->thread.joinable()) {
                worker->thread.join();
            }
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Push a task onto a specific pinned worker's queue and wake it.
    // Safe to call from both the main thread and active worker threads.
    void enqueue_on(size_t worker_id, std::function<void()> task) {
        const size_t slot = worker_id % workers_.size();
        {
            std::lock_guard<std::mutex> lock(done_mutex_);
            ++in_flight_;
        }
        {
            std::lock_guard<std::mutex> lock(workers_[slot]->mutex);
            workers_[slot]->tasks.emplace(std::move(task));
        }
        workers_[slot]->wake_cv.notify_one();
    }

    // Block until every queued and running task has finished.
    // Rethrows the first worker exception (if any) back to the caller.
    void wait_all() {
        std::exception_ptr err = nullptr;
        {
            std::unique_lock<std::mutex> lock(done_mutex_);
            done_cv_.wait(lock, [this] { return in_flight_ == 0; });
            err = std::exchange(first_exception_, nullptr);
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

    size_t size() const { return workers_.size(); }

private:
    struct Worker {
        std::queue<std::function<void()>> tasks;
        std::mutex mutex;
        std::condition_variable wake_cv;
        bool stop = false;
        std::thread thread;
    };

    void worker_loop(Worker* worker) {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(worker->mutex);
                worker->wake_cv.wait(lock, [worker] {
                    return !worker->tasks.empty() || worker->stop;
                });
                if (worker->stop && worker->tasks.empty()) {
                    return;
                }
                task = std::move(worker->tasks.front());
                worker->tasks.pop();
            }

            // Execute outside the queue lock so other threads can enqueue or pop work.
            std::exception_ptr caught = nullptr;
            try {
                task();
            } catch (...) {
                caught = std::current_exception();
            }

            // Release captured tensors before signaling completion to wait_all().
            task = nullptr;

            bool all_done = false;
            {
                std::lock_guard<std::mutex> lock(done_mutex_);
                if (caught && !first_exception_) {
                    first_exception_ = caught;
                }
                --in_flight_;
                all_done = (in_flight_ == 0);
            }
            if (all_done) {
                done_cv_.notify_one();
            }
        }
    }

    std::vector<std::unique_ptr<Worker>> workers_;
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
    size_t in_flight_ = 0;
    std::exception_ptr first_exception_ = nullptr;
};

} // namespace flb_router