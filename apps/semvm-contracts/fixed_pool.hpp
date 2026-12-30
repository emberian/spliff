#pragma once
// LinuxThreadPool publishes a new active count before advancing its
// generation. A worker skipped in the previous generation can observe the
// new count while still holding the old generation, then complete twice.
// Keep the team fixed so every background worker acknowledges every job.
// Scope the two aliases to common.hpp, which also calls par_for in bind_blob.
#define par_for original_par_for
#define bind_blob original_bind_blob
#include <spliff/common.hpp>
#undef bind_blob
#undef par_for

namespace spliff {
template<class Fn> inline void par_for(int n, Fn fn) {
    if (n <= 1 || n >= g_max_threads || g_in_par_for)
        return original_par_for(n, fn);
    original_par_for(g_max_threads, [&](int i) {
        if (i < n) fn(i);
    });
}

inline void bind_blob(Hash &h, const void *ptr, size_t n) {
    // The library's own chunk loop was defined before the adapter. Use
    // its serial path, retaining exactly the same chunking and transcript.
    struct Serial {
        bool prior = g_in_par_for;
        Serial() { g_in_par_for = true; }
        ~Serial() { g_in_par_for = prior; }
    } serial;
    original_bind_blob(h, ptr, n);
}
} // namespace spliff
