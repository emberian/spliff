#include "ratchet.hpp"
#include "blind.hpp"
#include "delta.hpp"
int main(int argc, char **argv) {
    @autoreleasepool {
        checkLock();
        setbuf(stdout, nullptr);
        if (argc < 4)
            return 2;
        string mode = argv[1], work = argv[2], base = argv[3];
        CHECK(work == "sha" || work == "simon");
        bool sim = work == "simon";
        if (mode == "verify")
            return verifyStandard(sim, base);
        if (mode == "verify-stream" || mode == "verify-corrupt" || mode == "verify-transplant" ||
            mode == "verify-round")
            return stream::verify(sim, base, mode);
        metalInit();
        if (mode == "stream")
            stream::run(sim, base);
        else if (mode == "seed" || mode == "tape")
            runBlind(sim, mode == "tape", base);
        else if (mode == "delta")
            runDelta(sim, argc == 5 ? atoi(argv[4]) : 1, base);
        else
            return 2;
    }
    return 0;
}
