/**
 * @file parallel_for.h
 * @brief A small persistent thread pool for the CPU preprocessing.
 *
 * The BVH builder runs a few hundred thousand short parallel loops on big scenes, so
 * the threads are created once instead of once per loop. The calling thread works too.
 * `OOC_THREADS=<n>` overrides the number of threads (used to measure scaling).
 */

#ifndef OOC_PARALLEL_FOR_H
#define OOC_PARALLEL_FOR_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ooc {

class ThreadPool {
public:
    static ThreadPool& get() {
        static ThreadPool pool;
        return pool;
    }

    /** Threads that take part in run(), the caller included. */
    int size() const { return static_cast<int>(m_workers.size()) + 1; }

    /** Calls fn(t) once for every t in [0, size()) and waits. Must not be called from inside fn. */
    void run(const std::function<void(int)>& fn) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_job = &fn;
            m_pending = static_cast<int>(m_workers.size());
            m_generation++;
        }
        m_wake.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lock(m_mutex);
        m_done.wait(lock, [this] { return m_pending == 0; });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_wake.notify_all();
        for (std::thread& t : m_workers) t.join();
    }

private:
    ThreadPool() {
        int threads = static_cast<int>(std::thread::hardware_concurrency());
        if (const char* env = std::getenv("OOC_THREADS")) threads = std::atoi(env);
        threads = std::max(1, threads);
        for (int t = 1; t < threads; t++) m_workers.emplace_back([this, t] { loop(t); });
    }

    void loop(int id) {
        unsigned seen = 0;
        for (;;) {
            const std::function<void(int)>* job = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_wake.wait(lock, [&] { return m_stop || m_generation != seen; });
                if (m_stop) return;
                seen = m_generation;
                job = m_job;
            }
            (*job)(id);
            std::lock_guard<std::mutex> lock(m_mutex);
            if (--m_pending == 0) m_done.notify_one();
        }
    }

    std::vector<std::thread> m_workers;
    std::mutex m_mutex;
    std::condition_variable m_wake, m_done;
    const std::function<void(int)>* m_job = nullptr;
    unsigned m_generation = 0;
    int m_pending = 0;
    bool m_stop = false;
};

/** Number of chunks worth running in parallel for n items (1 when n is small). */
inline int chunksFor(size_t n, size_t minPerChunk = 8192) {
    return static_cast<int>(std::max<size_t>(1, std::min<size_t>(ThreadPool::get().size(), n / minPerChunk)));
}

/** Splits [0, n) into `chunks` contiguous ranges and calls fn(chunk, begin, end) for each. */
template <class F>
void parallelChunks(size_t n, int chunks, F&& fn) {
    if (chunks <= 1) {
        fn(0, size_t(0), n);
        return;
    }
    ThreadPool::get().run([&](int t) {
        if (t < chunks) fn(t, n * t / chunks, n * (t + 1) / chunks);
    });
}

/** Calls fn(i) for every i in [0, count), handing the indices out dynamically. */
template <class F>
void parallelForEach(size_t count, F&& fn) {
    std::atomic<size_t> next{0};
    ThreadPool::get().run([&](int) {
        for (size_t i = next++; i < count; i = next++) fn(i);
    });
}

} // namespace ooc

#endif // OOC_PARALLEL_FOR_H
