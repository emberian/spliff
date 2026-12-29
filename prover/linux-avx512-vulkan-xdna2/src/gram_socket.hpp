#pragma once
#include "common.hpp"
// An inherited local socketpair is used only in the XDNA experiment.
// The worker receives packed columns and returns the full integer Gram.
static void transferGram(bool sendData, void *ptr, size_t n) {
    const char *env = getenv("GRAM_FD");
    CHECK(env);
    int fd = atoi(env);
    CHECK(fd >= 3);
    auto p = (u8 *)ptr;
    while (n) {
        ssize_t step = sendData ? write(fd, p, n) : read(fd, p, n);
        if (step < 0 && errno == EINTR)
            continue;
        CHECK(step > 0);
        p += step;
        n -= step;
    }
}
