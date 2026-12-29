#pragma once
#include "delegation.hpp"

namespace delegation {
// Hash the prior state without duplicating the entire image table.
inline Digest prior_state(const Job &job) {
    size_t offset = size_t(job.extra[0]) * job.cw();
    auto &images = job.pins.images;
    Hash h("spliff/delegation/state/v1");
    h.put(job.cone.cone_sha256);
    h.bytes(images.data(), offset * sizeof(u32));
    h.bytes(job.extra.data() + 1, job.cw() * sizeof(u32));
    offset += job.cw();
    h.bytes(images.data() + offset, (images.size() - offset) * sizeof(u32));
    return h.digest();
}
inline bool changed_one(const Job &job) {
    u32 col = job.extra[0];
    if (col >= K) return false;
    auto old = job.extra.data() + 1;
    for (int j = 0; j < job.cw(); ++j)
        if (old[j] >= P_B4[j / (job.cw() / 2)]) return false;
    return !std::equal(old, old + job.cw(), job.pins.images.data() + col * job.cw()) &&
           !memcmp(prior_state(job).data(), old + job.cw(), sizeof(Digest));
}

#ifdef SPLIFF_ENABLE_METAL
// Save only the dirty column's old first block. All clean columns retain
// the exact inputs and blinds used in the full updated commitment.
inline vector<u64> edit(Job &job, WitnessInputs &witness) {
    int dirty = job.extra[0] = arc4random_uniform(K);
    auto src = witness.priv_in.data() + dirty * job.cone.inputs;
    vector<u64> scratch;
    job.cone.eval_64lanes(src, 1, nullptr, nullptr, 0, nullptr, scratch);
    auto first = scratch.begin() + job.cone.wbase;
    int rows = job.pub.shape.H_blk / 64;
    require(job.cone.n >= u32(rows), "delta block");
    vector<u64> old(first, first + rows);
    src[0] ^= 1;
    auto dst = job.profile.sim ? src + job.native.inputs : job.pub.pub.data() + dirty * job.cone.outputs;
    job.native.eval_64lanes(src, 1, nullptr, nullptr, 0, dst, scratch);
    return old;
}

inline void update(Job &job, const SharedBlockB4Key &key, std::span<const u64> old,
                   std::span<const u32> bits, std::span<const i32> r) {
    const auto &s = job.pub.shape;
    int dirty = job.extra[0], rlen = key.blind_rings * 256;
    int ab = dirty * s.B_blks;
    vector<i64> mask(rlen);
    CdtGaussianSampler(os_urandom_32()).fill_gaussian(mask.data(), mask.size(), 7);
    vector<i32> x(s.H_blk);
    for (int j = 0; j < s.H_blk; ++j) x[j] = (old[j / 64] >> (j % 64)) & 1;
    auto image = job.extra.data() + 1;
    key.commit_signed_block_with_blind(x.data(), 1, mask.data(), image);
    memcpy(image + key.cw, prior_state(job).data(), sizeof(Digest));

    for (int j = 0; j < s.H_blk; ++j)
        x[j] = int((bits[ab * (s.H_blk / 32) + j / 32] >> (j % 32)) & 1) - x[j];
    for (int j = 0; j < rlen; ++j) mask[j] = i64(r[ab * rlen + j]) - mask[j];
    vector<u32> delta(key.cw);
    key.commit_signed_block_with_blind(x.data(), 1, mask.data(), delta.data());
    for (int j = 0; j < key.cw; ++j)
        require((u64(image[j]) + delta[j]) % P_B4[j / (key.cw / 2)] ==
                job.pins.images[dirty * key.cw + j], "delta/full recomputation");
    require(changed_one(job), "unchanged column");
}
#endif
} // namespace delegation
