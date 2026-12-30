#pragma once
// Within each hop, reuse the Ampere extension-field product and fold.
// The shared round driver still applies Libra and derives every challenge.
inline void k0_table_rounds(auto &p, auto &q, size_t len, int first, int vars, K0RoundDriver &driver) {
    dev::Frame frame;
    cap_roots();
    auto a = dev::upload(&p[0], len), b = dev::upload(&q[0], len);
    auto x = dev::alloc<K0_36>(len / 2), y = dev::alloc<K0_36>(len / 2);
    auto sums = dev::alloc<RoundK0_36>(256);
    for (int i = first; i < vars; i++) {
        int groups = std::min(256, int((len + 63) / 64));
        dev::launch("capRound", {groups}, 256, a, b, sums, int(len));
        vector<RoundK0_36> parts(groups);
        dev::read(parts.data(), sums, groups);
        RoundK0_36 r{};
        for (auto &s : parts) {
            r.at0 = r.at0 + s.at0;
            r.at1 = r.at1 + s.at1;
            r.leading = r.leading + s.leading;
        }
        auto challenge = driver.send(i, r);
        dev::launch("capInterpolate", {int((len + 63) / 64)}, 256, a, b, x, y, challenge, int(len));
        len /= 2;
        std::swap(a, x);
        std::swap(b, y);
    }
    SPLIFF_CHECK(len == 1);
    p[0] = dev::scalar<K0_36>(a);
    q[0] = dev::scalar<K0_36>(b);
}
