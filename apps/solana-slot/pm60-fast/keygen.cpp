#include "common.h"
#include <cstdio>
int main() {
    static Key60 key;
    fill_key(&key);
    auto f = fopen("slot_key.bin", "wb");
    return !f || fwrite(&key, 1, sizeof key, f) != sizeof key || fclose(f);
}
