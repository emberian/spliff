#pragma once
#include "delegation.hpp"

namespace delegation {
inline Digest state(const Job &job, const vector<u32> &images) {
    Hash h("spliff/delegation/state/v1");
    h.put(job.cone.cone_sha256);
    h.bytes(images.data(), images.size() * sizeof(u32));
    return h.digest();
}
inline bool changed_one(const Job &job) {
    u32 col = job.extra[0];
    if (col >= K) return false;
    auto prior = job.pins.images;
    auto old = job.extra.data() + 1;
    for (int j = 0; j < job.cw(); ++j) {
        if (old[j] >= P_B4[j / (job.cw() / 2)]) return false;
        prior[col * job.cw() + j] = old[j];
    }
    return prior != job.pins.images &&
           !memcmp(state(job, prior).data(), old + job.cw(), sizeof(Digest));
}

#ifdef SPLIFF_ENABLE_METAL
// Reconstruct the previous first-block cache using the same blind on clean
// columns and independent randomness for the replaced column. Update just
// that column by committing the signed bit and blind differences.
inline void update(Job &job, const SharedBlockB4Key &key, const WitnessInputs &old,
                   std::span<const u32> bits, std::span<const i32> r) {
    const auto &s = job.pub.shape;
    int dirty = job.extra[0], rlen = key.blind_rings * 256;
    vector<i64> old_blind(rlen);
    CdtGaussianSampler(os_urandom_32()).fill_gaussian(old_blind.data(), old_blind.size(), 7);
    vector<u32> previous(job.words()), delta(key.cw);
    par_for(K, [&](int col) {
        vector<u64> w(s.n), v(s.n), scratch;
        job.cone.eval_64lanes(old.priv_in.data() + col * s.total_inputs, 1,
                              w.data(), v.data(), 1, nullptr, scratch);
        vector<i32> x(s.H_blk);
        for (int j = 0; j < s.H_blk; ++j) x[j] = (w[j / 64] >> (j % 64)) & 1;
        int ab = col * s.B_blks;
        vector<i64> mask(r.data() + ab * rlen, r.data() + (ab + 1) * rlen);
        key.commit_signed_block_with_blind(x.data(), 1, col == dirty ? old_blind.data() : mask.data(),
                                           previous.data() + col * key.cw);
        if (col != dirty) return;
        for (int j = 0; j < s.H_blk; ++j)
            x[j] = int((bits[ab * (s.H_blk / 32) + j / 32] >> (j % 32)) & 1) - x[j];
        for (int j = 0; j < rlen; ++j) mask[j] -= old_blind[j];
        key.commit_signed_block_with_blind(x.data(), 1, mask.data(), delta.data());
    });
    auto image = previous.data() + dirty * key.cw;
    std::copy_n(image, key.cw, job.extra.data() + 1);
    memcpy(job.extra.data() + 1 + key.cw, state(job, previous).data(), sizeof(Digest));
    for (int j = 0; j < key.cw; ++j)
        image[j] = (u64(image[j]) + delta[j]) % P_B4[j / (key.cw / 2)];
    require(previous == job.pins.images && changed_one(job), "delta/full recomputation");
}
#endif
} // namespace delegation
