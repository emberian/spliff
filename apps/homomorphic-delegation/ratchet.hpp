#pragma once
#include "delegation.hpp"

namespace delegation {
// Four columns per epoch. Bind each epoch's ordered images and outputs,
// including the epoch number and previous checkpoint, before settlement.
inline vector<u32> checkpoints(const Job &job) {
    static_assert(K % epochs == 0);
    constexpr int cols = K / epochs;
    vector<u32> chain(epochs * 8);
    Digest previous{};
    for (int e = 0; e < epochs; ++e) {
        Hash h("spliff/delegation/epoch/v1");
        h.put(job.cone.cone_sha256);
        h.put(previous);
        h.put(e);
        h.bytes(job.pins.images.data() + e * cols * job.cw(), cols * job.cw() * sizeof(u32));
        h.bytes(job.pub.pub.data() + e * cols * job.cone.outputs, cols * job.cone.outputs * sizeof(u64));
        previous = h.digest();
        memcpy(chain.data() + e * 8, previous.data(), sizeof(previous));
    }
    return chain;
}
} // namespace delegation
