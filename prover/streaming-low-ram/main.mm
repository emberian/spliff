#include "trace_test.hpp"
#include "prove.hpp"
#include "verify.hpp"
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            checkLock();
            setbuf(stdout, nullptr);
            double start = ms();
            if (argc == 2 && string(argv[1]) == "trace-test") {
                testTrace(Dimensions(false, 16384));
                testTrace(Dimensions(true, 65536));
                testTrace(Dimensions(false, 262144));
                return 0;
            }
            require(argc == 6, "usage: stream stream|compact|verify sha|simon count public proof");
            string mode = argv[1], work = argv[2];
            require(work == "sha" || work == "simon", "workload");
            Dimensions s(work == "simon", std::stoi(argv[3]));
            bool reading = mode == "verify";
            Channel wire(argv[5], !reading), pub(argv[4], !reading);
            require(wire.pipe == pub.pipe, "both paths must use pipe together");
            if (reading) {
                verify(s, pub, wire);
            } else {
                require(mode == "stream" || mode == "compact", "mode");
                @autoreleasepool {
                    metalInit();
                }
                sampleMemory();
                prove(s, mode == "compact", pub, wire);
            }
            double elapsed = ms() - start;
            printf("OK mode=%s work=%s count=%d bits=%llu bytes=%zu proof=%s public=%s wall_ms=%.6f "
                   "rate=%.3f\n",
                   mode.c_str(), s.name(), s.count(), u64(s.m) * K, wire.bytes, wire.sha.hex().c_str(),
                   pub.sha.hex().c_str(), elapsed, s.count() * 1000 / elapsed);
            reportMemory();
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 1;
        }
    }
}
