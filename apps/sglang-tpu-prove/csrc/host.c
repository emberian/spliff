// Process statistics the transcript profiler asks for.
#include <stdint.h>
#include <sys/resource.h>

int64_t spark_peak_rss(void) {
    struct rusage r;
    return getrusage(RUSAGE_SELF, &r) == 0 ? (int64_t)r.ru_maxrss : -1;
}
