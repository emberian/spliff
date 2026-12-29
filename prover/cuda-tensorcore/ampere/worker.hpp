#pragma once
#if defined(_WIN32) && defined(VERIFIER_ONLY)
#include <atomic>
#include <thread>
// One short-lived team per verifier process. The main thread participates
// in each job. No statement, challenge or projection survives a process.
class VerifyTeam {
    struct alignas(64) Counter {
        std::atomic<int> n{0};
    };
    Counter next, epoch, finished;
    std::vector<std::thread> workers;
    int count = 0;
    void *arg = nullptr;
    void (*apply)(void *, int) = nullptr;
    void consume() {
        for (int i = next.n.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next.n.fetch_add(1, std::memory_order_relaxed))
            apply(arg, i);
    }
    void work() {
        for (int last = 0;;) {
            int now;
            while ((now = epoch.n.load(std::memory_order_acquire)) == last)
                _mm_pause();
            if (now < 0)
                return;
            last = now;
            consume();
            finished.n.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void stop() {
        epoch.n.store(-1, std::memory_order_release);
        for (auto &t : workers)
            t.join();
    }

  public:
    VerifyTeam() {
        const char *v = getenv("OMP_NUM_THREADS");
        int n = v ? std::clamp(atoi(v), 1, 16) : 8;
        try {
            for (int i = 1; i < n; i++)
                workers.emplace_back([this] { work(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~VerifyTeam() { stop(); }
    template <class Fn> void run(int n, Fn &f) {
        if (n < 4 || workers.empty()) {
            for (int i = 0; i < n; i++)
                f(i);
            return;
        }
        arg = &f;
        apply = [](void *p, int i) { (*static_cast<Fn *>(p))(i); };
        count = n;
        next.n.store(0, std::memory_order_relaxed);
        finished.n.store(0, std::memory_order_relaxed);
        epoch.n.fetch_add(1, std::memory_order_release);
        consume();
        while (finished.n.load(std::memory_order_acquire) != int(workers.size()))
            _mm_pause();
    }
};
inline VerifyTeam &team() {
    static VerifyTeam t;
    return t;
}
template <class Fn> void par(int n, Fn f) { team().run(n, f); }
#endif
