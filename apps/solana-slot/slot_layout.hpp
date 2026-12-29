#pragma once
#include <spliff/stage1.hpp>
namespace slot {
using namespace spliff;
struct Descriptor {
    const u8 *data;
    size_t len;
};
struct Claim {
    array<u8, 32> binding;
    u64 count, cu, sigs;
    const u8 *pre, *post, *fee_cone;
    size_t fee_len;
    Descriptor sha, swap, ed, blake;
    u64 slot, parent;
    const u8 *roots;
    array<u8, 32> first_chain, poh_start, poh_end;
};
// All sizes below count bits per column. Keep the linear checks out of
// auxiliary streams. The low eight bits of the row index select a column.
struct Layout {
    int tx, fees, accounts, counter, bytes, ports, ports_n, delta, carry, end, height;
    int ed, points, restored, cpi, privileges;
    explicit Layout(u64 count) {
        if (count != 557 && count != 533)
            throw std::runtime_error("unsupported capture");
        tx = int(count);
        fees = tx == 557 ? 7431 : 15131;
        accounts = tx == 557 ? 1452 : 1337;
        counter = ((fees + 255) / 256) * 640;
        points = tx == 557 ? 3480 : 2502;
        privileges = tx == 557 ? 2888 : 2423;
        ed = counter + ((tx + 1) / 2) * 64;
        restored = ed + ((points + 255) / 256) * 512;
        cpi = restored + 64;
        bytes = cpi + 128;
        ports = bytes + 256 * 96;
        ports_n = tx == 557 ? 25424 : 37454;
        delta = ports + int(std::bit_ceil(unsigned(ports_n)) / 256) * 320;
        height = (tx == 557 ? 142 : 97) * 65536;
        carry = delta + accounts * 128;
        end = carry + 64;
    }
    static int lane(const u8 *p, int j) { return p[2 * j] | int(p[2 * j + 1]) << 8; }
};
#ifdef SPLIFF_ENABLE_METAL
size_t open(const Claim &, const array<u8, 32> &, int rows, SharedBuf<u32> &w, SharedBuf<u32> &v,
            SharedBuf<u32> &g, u8 *dst, size_t cap, bool self_check);
#endif
} // namespace slot
