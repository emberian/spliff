#include "solvers.hpp"
using namespace opt;
// Run the optimization alone. Each invocation receives one problem.
extern "C" __attribute__((section(".entry"))) int solve(const void *in, void *out) {
#if ACTIVE == 0
    clear(*(const Book *)in, *(Trade *)out);
#elif ACTIVE == 1
    return route(*(const Network *)in, *(Route *)out);
#elif ACTIVE == 2
    *(Set *)out = independent(*(const Graph *)in);
#else
#error unknown solver
#endif
    return 1;
}
