// Test-only native ISA oracle. No receipt or proof code is linked here.
#include "vm.hpp"
int main(int argc, char **argv) {
    @autoreleasepool {
        checkLock();
        CHECK(argc == 3);
        Image im(argv[1]);
        Log l;
        execute(im, std::stoul(argv[2]), l);
        for (auto &row : l.rows)
            printf("%u %llu\n", im.code[row.rom], (unsigned long long)row.z);
    }
}
