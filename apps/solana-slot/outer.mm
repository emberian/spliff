#define SPLIFF_ENABLE_METAL
#include "slot_outer.hpp"

namespace slot {
size_t open(const Claim &claim, const array<u8, 32> &leaf, int rows, SharedBuf<u32> &w,
            SharedBuf<u32> &v, SharedBuf<u32> &g, u8 *dst, size_t cap, bool self_check) {
    @autoreleasepool {
        slot::RowWire proof;
        prove_or_verify(claim, proof, rows, leaf, &w, &v, &g, self_check);
        if (proof.buf.size() > cap)
            throw std::runtime_error("slot proof exceeds wire limit");
        memcpy(dst, proof.buf.data(), proof.buf.size());
        return proof.buf.size();
    }
}
} // namespace slot
