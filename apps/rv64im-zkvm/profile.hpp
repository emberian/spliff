#pragma once
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>
// Optional wall-clock spans and counters on the proving thread.
// RV_PROFILE=1 adds them to the JSON report.
struct Span {
    static inline std::map<std::string, double> total;
    static inline const bool on = getenv("RV_PROFILE") != nullptr;
    static inline std::vector<std::pair<std::string, uint64_t>> marks;
    static double now() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    static void mark(std::string label, uint64_t value) {
        if (on)
            marks.emplace_back(std::move(label), value);
    }
    static inline const char *scope = "host";
    static void add(std::string label, double value) {
        if (on)
            total[label] += value;
    }
    const char *name;
    double start;
    explicit Span(const char *n) : name(n), start(on ? now() : 0) {}
    ~Span() {
        if (on)
            total[name] += now() - start;
    }
};
