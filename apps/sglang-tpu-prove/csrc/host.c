// Process statistics the transcript profiler asks for.
#include <stdint.h>
#include <sys/resource.h>

int64_t spark_peak_rss(void) {
    struct rusage r;
    return getrusage(RUSAGE_SELF, &r) == 0 ? (int64_t)r.ru_maxrss : -1;
}

// Q4TEXT uses the same plane order as the standalone WebAssembly verifier.
// Other protocols retain their original terminal and transcript version.
#include <stdbool.h>
#include <stddef.h>

static _Thread_local bool planes;

bool q4_plane_order(bool enabled) {
    bool previous = planes;
    planes = enabled;
    return previous;
}

typedef bool bind_fn(size_t, const int8_t *, size_t, size_t, uint64_t *, bool, bool);
typedef size_t open_fn(bool, bool, const uint8_t *, const int8_t *, const uint64_t *,
                       const uint64_t *, const uint64_t *, size_t, size_t, size_t,
                       uint8_t *, size_t);
extern bind_fn legacy_bind, plane_bind;
extern open_fn legacy_open, plane_open;

bool spark_plane_lift(void) { return planes; }

bool spark_bind(size_t index, const int8_t *digits, size_t len, size_t rank, uint64_t *out,
                bool ct, bool amx) {
    return (planes ? plane_bind : legacy_bind)(index, digits, len, rank, out, ct, amx);
}

size_t spark_open(bool proving, bool ct, const uint8_t *seed, const int8_t *data,
                  const uint64_t *images, const uint64_t *weights, const uint64_t *target,
                  size_t count, size_t len, size_t folded, uint8_t *bytes, size_t size) {
    return (planes ? plane_open : legacy_open)(proving, ct, seed, data, images, weights, target,
                                               count, len, folded, bytes, size);
}
