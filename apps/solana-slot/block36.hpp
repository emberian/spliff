#pragma once
#include "tucked.hpp"

namespace slot::blocks {
using namespace paired;
constexpr int width = tucked::period36, rank = rankFirst, cols = 256;
constexpr int radix = 1 << 18;
static_assert(width == 2048 && Q36 == u64(radix) * radix - 303);
static_assert(u128(width) * D * Q36 < P / 2);

inline i64 centered(u64 v, u64 p) { return i64(v) - (v > p / 2 ? i64(p) : 0); }
inline int low(i64 v) { return int((v + radix / 2) & (radix - 1)) - radix / 2; }

// Both sides use the same 2048 polynomials per rank. Keep the two
// coefficient halves in transform order for the *integer* opening below.
#ifdef CAP_EMBEDDED
extern "C" const i32 slot_block_rows[][128];
#endif
struct Key {
    StreamMatrix36 crs{"solcap/slot/packed-block/v6", 0};
#ifdef SPLIFF_ENABLE_METAL
    Matrix split{2 * rank, width};
    // The Shoup quotient determines the residue for either 31-bit
    // prime. Store one word per frequency, as for the local B4 key.
    SharedBuf<u32> freq{2 * rank * width * D, true};
    SharedBuf<u32> lut{2 * 8 * 256 * D, true};
    SharedBuf<Shoup31> inverse{2 * D, true};

    // Restrict the 256-point negacyclic transform to the subring X^4.
    // Its first six butterfly stages are exactly the 64-point transform.
    static void transform(const NTT256 &ntt, u32 *v) {
        u32 p = ntt.p;
        int k = 1;
        for (int d = D / 2; d; d /= 2)
            for (int b = 0; b < D; b += 2 * d) {
                u32 w = ntt.z[k++].w;
                for (int j = b; j < b + d; ++j) {
                    u32 a = v[j], t = u64(w) * v[j + d] % p;
                    v[j] = a + t >= p ? a + t - p : a + t;
                    v[j + d] = a >= t ? a - t : a + p - t;
                }
            }
    }
#endif
    Poly poly(int k, int r) const {
        array<K0_36, 8> slots;
        Poly raw, out;
        crs.expand_poly(k, r, raw.data());
        for (int s = 0; s < 8; ++s)
            std::copy_n(raw.data() + s * 8, 8, slots[s].c.data());
        ring36().k0_slots_to_poly(slots, out.data());
        return out;
    }
#ifdef SPLIFF_ENABLE_METAL
    Key() {
        NTT256 ntt[] = {NTT256(P_B4[0]), NTT256(P_B4[1])};
        for (int h = 0; h < 2; ++h) {
            u32 p = P_B4[h];
            inverse[h * D] = make_shoup31(mod_pow31(D, p - 2, p), p);
            for (int i = 1; i < D; ++i)
                inverse[h * D + i] = make_shoup31(mod_pow31(ntt[h].z[i].w, p - 2, p), p);
            for (int i = 0; i < 8 * 256; ++i) {
                u32 *v = lut.p + (h * 2048 + i) * D;
                std::fill_n(v, D, 0);
                for (int j = 0; j < 8; ++j)
                    v[8 * (i / 256) + j] = (i >> j) & 1;
                transform(ntt[h], v);
            }
        }
        par_for(rank * width, [&](int i) {
            auto a = poly(i / width, i % width);
            Poly lo, hi;
            for (int j = 0; j < D; ++j) {
                i64 x = centered(a[j], Q36);
                lo[j] = fp61_from_signed(low(x));
                hi[j] = fp61_from_signed((x - low(x)) / radix);
            }
            split.a[2 * (i / width) * width + i % width] = fft(lo);
            split.a[(2 * (i / width) + 1) * width + i % width] = fft(hi);
            for (int h = 0; h < 2; ++h) {
                u32 p = P_B4[h], v[D];
                for (int j = 0; j < D; ++j) {
                    i64 x = centered(a[j], Q36) % p;
                    v[j] = x < 0 ? x + p : x;
                }
                transform(ntt[h], v);
                for (int j = 0; j < D; ++j)
                    freq[(h * rank * width + i) * D + j] = make_shoup31(v[j], p).s;
            }
        });
    }
#endif
};

// C[b,k,limb,column] is stored in coefficient order. The final block
// may be short. Neither its key range nor its output aliases block zero.
struct Commitments {
    int n, blocks;
    Section images, quotient, carry;
    explicit Commitments(int rows, paired::Layout &l)
        : n(rows / D), blocks(ceildiv(n, width)), images(l.take(blocks * rank * 2 * cols * D, 1)) {
        require(rows % D == 0 && blocks > 0, "R36 row count");
    }
    void reserve(paired::Layout &l) {
        quotient = l.take(blocks * rank * D, 2);
        carry = l.take(blocks * rank * D, 2);
    }
#ifdef SPLIFF_ENABLE_METAL
    void send(const Key &key, const SharedBuf<u32> &w, Data &x) const {
        require(w.n == size_t(cols) * n * 2, "R36 packed input");
        // Both NTT primes together cover the signed integer product.
        // Convert back to coefficients and reduce mod Q36 only once.
        static_assert(u64(P_B4[0]) * P_B4[1] > u64(width) * D * Q36);
        constexpr int parts = 16, batch = 4;
        SharedBuf<u32> tmp(size_t(batch) * 2 * rank * cols * parts * D, true);
        SharedBuf<u32> crt(size_t(batch) * 2 * rank * cols * D, true);
        for (int start = 0; start < blocks; start += batch) {
            int count = std::min(batch, blocks - start);
            run("slot_block36", cols / 2, count * parts * 2,
                {w.mtl, key.freq.mtl, key.lut.mtl, tmp.mtl}, {u32(n), u32(start), parts, rank});
            run("slot_inverse36", cols / 2, count * rank * 2, {tmp.mtl, key.inverse.mtl, crt.mtl},
                {parts, rank});
            run("slot_reduce36", cols * D / 128, count * rank, {crt.mtl, x.mtl},
                {u32(images.off), u32(start), rank,
                 mod_pow31(P_B4[0] % P_B4[1], P_B4[1] - 2, P_B4[1])});
        }
    }

    // Independent coefficient-space reference, including the short tail.
    void check(const Key &key, const SharedBuf<u32> &w, const Data &x) const {
        std::atomic<bool> ok = true;
        par_for(blocks * rank, [&](int bk) {
            int b = bk / rank, k = bk % rank;
            i64 acc[D]{};
            for (int i = 0; i < width && b * width + i < n; ++i) {
                int r = b * width + i;
                u64 word = u64(w[2 * r]) | (u64(w[2 * r + 1]) << 32);
                if (!word)
                    continue;
                auto a = key.poly(k, i);
                for (; word; word &= word - 1) {
                    int bit = std::countr_zero(word);
                    for (int j = 0; j < D; ++j)
                        acc[(j + bit) % D] += j + bit < D ? i64(a[j]) : -i64(a[j]);
                }
            }
            const i32 *v = x.p + images.off + bk * 2 * cols * D;
            for (int j = 0; j < D; ++j)
                if (centered(q36_from_signed(acc[j]), Q36) != v[j] + i64(radix) * v[cols * D + j])
                    ok = false;
        });
        require(ok, "R36 block column parity");
    }

    void lift(const Key &key, const Fold &beta, Section z, Data &x) const {
#ifdef SLOT_CUDA
        // reserve_tail zeroed the inactive half of the last block.
        Frame frame;
        auto az = matrix_device(upload(key.split.a.p, key.split.a.n), width, 2 * rank,
                                SlotBuffers::digits(x, z.off, blocks * width * D), blocks, 0, 0);
        int count = blocks * rank * D;
        auto bc = matrix_device(upload(beta.f.data(), cols), cols, 1,
                                SlotBuffers::digits(x, images.off, images.len()), blocks * rank * 2, 0, 0);
        auto bad = alloc<u32>(1);
        dev::check(cuMemsetD32(bad, 0, 1));
        require(carry.off == quotient.off + 2 * count && carry.off + 2 * count <= z.off, "lift layout");
        auto planes = SlotBuffers::active->images + quotient.off * sizeof(i32);
        launch("lift_planes", {ceildiv(count, 256)}, 256, az, bc, planes, bad, count);
        require(dev::scalar<u32>(bad) == 0, "signed block lift");
        if (!getenv("SLOT_SELF_CHECK"))
            return;
        // Exercise the complete signed 128-bit reference on the same
        // two products, including the half block at the end.
        Values a(2 * count), c(2 * count);
        dev::read(a.data(), az, a.size());
        dev::read(c.data(), bc, c.size());
#else
        // z is the last section. Use a separate padded view to keep the
        // ragged tail independent of the next column and of buffer capacity.
        Data padded(blocks * width * D, true);
        std::copy_n(x.p + z.off, z.n, padded.p);
        std::fill(padded.p + z.n, padded.p + padded.n, 0);
        auto a = commit(key.split, padded, 0, blocks);
        Matrix challenge(1, cols);
        std::copy(beta.f.begin(), beta.f.end(), challenge.a.p);
        auto c = commit(challenge, x, images.off, blocks * rank * 2);
#endif
        for (int i = 0; i < blocks * rank * D; ++i) {
            int j = i / D * 2 * D + i % D;
            i64 lo = centered(a[j], P) - centered(c[j], P);
            i64 hi = centered(a[j + D], P) - centered(c[j + D], P);
            i128 full = i128(hi) * radix + lo;
            require(full % Q36 == 0, "R36 block fold");
            i64 d = full / Q36;
            auto write = [&](Section dst, i64 v) {
                int a = int((v + 32768) & 65535) - 32768;
                i64 b = (v - a) / 65536;
                require(b >= -32768 && b <= 32767, "R36 lift capacity");
                x[dst.off + j] = a;
                x[dst.off + j + D] = int(b);
            };
            write(quotient, d);
            write(carry, radix * d - hi);
        }
#ifdef SLOT_CUDA
        vector<i32> actual(4 * count);
        dev::read(actual.data(), planes, actual.size());
        require(std::equal(actual.begin(), actual.end(), x.p + quotient.off), "exact lift parity");
#endif
    }
#endif

    // Let L,H be the low and high halves of A*z - sum_j beta_j C_j.
    // Check L + 303*d - radix*h = 0 and H + h - radix*d = 0.
    // Each product half has at most 2^17 terms of size <= 2^32
    // for z, or 2^14 terms of size <= 2^18 for beta. Both equalities
    // fit p61 including each two-plane signed carry and quotient.
    void bind(const Key &key, const Fold &beta, Section z, System &s) const {
        auto weights = s.random(blocks);
        Hom hom(s, 2 * rank);
#ifndef SPLIFF_ENABLE_METAL
        {
            (void)key;
            auto p = static_cast<tucked::NativePoint *>(s.point);
            require(z.d == 1 && images.d == 1 && images.off == 0, "block contraction layout");
            auto mix = p->pages(z.off / D, 2, blocks, n, weights);
            // Transform the 40 duals back to coefficient order once.
            // This eliminates a forward FFT for every key polynomial
            // and both expanded matrix allocations on the verifier.
            vector<FR> dual(2 * rank);
            vector<array<Poly, 3>> coeff(2 * rank);
            for (int k = 0; k < 2 * rank; ++k) {
                dual[k] = p->dual(hom.f[k]);
                for (int j = 0; j < 3; ++j)
                    coeff[k][j] = ifft(dual[k][j]);
            }
            Weights terms(width);
            par_for(width, [&](int r) {
                i128 sum[3]{};
                for (int k = 0; k < rank; ++k) {
#ifdef CAP_EMBEDDED
                    const auto &poly = slot_block_rows[r * rank + k];
#else
                    auto poly = key.poly(k, r);
#endif
                    for (int i = 0; i < D; ++i) {
#ifdef CAP_EMBEDDED
                        i64 lo = poly[i], hi = poly[i + D];
#else
                        i64 x = centered(poly[i], Q36);
                        i64 lo = low(x), hi = (x - lo) / radix;
#endif
                        for (int j = 0; j < 3; ++j)
                            sum[j] += i128(lo) * coeff[2 * k][j][i] + i128(hi) * coeff[2 * k + 1][j][i];
                    }
                }
                F t{fp61_from_signed(sum[0]), fp61_from_signed(sum[1]), fp61_from_signed(sum[2])};
                terms[r] = t.times(32) * mix[r];
            });
            for (F t : terms)
                p->value = p->value + t;
            Weights right(2 * rank * cols);
            par_for(2 * rank, [&](int k) {
                for (int j = 0; j < cols; ++j)
                    right[k * cols + j] = paired::Point::dot(beta.f[j], dual[k]);
            });
            // Each image covers exactly ten aligned native pages.
            // Separate the within-page and page weights before applying
            // the independent block coefficients.
            constexpr int page = tucked::page_rings, pages = 2 * rank * cols / page;
            static_assert(pages * page == 2 * rank * cols && width == 2 * page);
            terms.resize(pages);
            par_for(pages, [&](int k) {
                F lo{}, hi{};
                for (int i = 0; i < page; ++i)
                    lo = lo + right[k * page + i] * p->within[i];
                for (int b = 0; b < blocks; ++b)
                    hi = hi + weights[b] * p->page[b * pages + k];
                terms[k] = lo * hi;
            });
            for (F t : terms)
                p->value = p->value - t;
            // The carry and quotient use the same two 64-coefficient
            // masks at every block. Contract each mask only once per
            // rank, then apply the two signed-limb weights per block.
            for (int k = 0; k < rank; ++k) {
                F lo{}, hi{};
                for (int j = 0; j < D; ++j) {
                    lo = lo + p->lo[j] * hom.u[2 * k * D + j];
                    hi = hi + p->lo[j] * hom.u[(2 * k + 1) * D + j];
                }
                F q{}, h{};
                for (int b = 0; b < blocks; ++b) {
                    q = q + weights[b] * p->scale(quotient, b * rank + k);
                    h = h + weights[b] * p->scale(carry, b * rank + k);
                }
                p->value = p->value + q * (lo.times(303) - hi.times(radix)) + h * (hi - lo.times(radix));
            }
        }
#else
        {
            auto &a = key.split;
            Weights row(width * D), right(2 * rank * cols * D);
            par_for(width, [&](int r) {
                FR acc{};
                for (int k = 0; k < 2 * rank; ++k)
                    mac(acc, a.at(k, r), hom.f[k], true);
                decode(acc, row.data() + r * D);
            });
            par_for(2 * rank * cols, [&](int i) {
                FR acc{};
                mac(acc, beta.f[i % cols], hom.f[i / cols], true);
                decode(acc, right.data() + i * D);
            });
#ifdef SLOT_CUDA
            s.images.blocks(row, weights);
            require(images.off == 0 && images.len() == s.images.skip, "image prefix");
            s.images.right = std::move(right);
            s.images.block_scale = weights;
#else
            par_for(blocks, [&](int b) {
                int limit = std::min(width, n - b * width) * D;
                F *q = s.q.data() + z.off + b * width * D;
                for (int i = 0; i < limit; ++i)
                    q[i] = q[i] + weights[b] * row[i];
                q = s.q.data() + images.off + b * right.size();
                for (size_t i = 0; i < right.size(); ++i)
                    q[i] = q[i] - weights[b] * right[i];
            });
#endif
        }
#ifdef SLOT_CUDA
        // The two lift planes use exactly the same block weight as C.
        // Leave them factored until the low seven sumcheck coordinates
        // have been consumed. The verifier still checks both congruences.
        constexpr int stride = 2 * rank * D;
        require(quotient.len() == blocks * stride && carry.off == quotient.off + quotient.len() &&
                    carry.len() == quotient.len(), "auxiliary planes");
        auto &f = s.images;
        f.aux_start = quotient.off - f.skip;
        f.aux.resize(2 * stride);
        for (int j = 0; j < stride; j += 2 * D)
            for (int i = j; i < j + D; ++i) {
                F lo = hom.u[i], hi = hom.u[i + D];
                f.aux[i] = lo.times(303) - hi.times(radix);
                f.aux[i + D] = f.aux[i].times(65536);
                f.aux[stride + i] = hi - lo.times(radix);
                f.aux[stride + i + D] = f.aux[stride + i].times(65536);
            }
#else
        for (int i = 0; i < blocks * rank * D; ++i) {
            int j = (i / D % rank) * 2 * D + i % D;
            F lo = hom.u[j] * weights[i / (rank * D)];
            F hi = hom.u[j + D] * weights[i / (rank * D)];
            s.add(quotient, i, lo.times(303) - hi.times(radix));
            s.add(carry, i, hi - lo.times(radix));
        }
#endif
#endif
    }
};
#ifdef SPLIFF_ENABLE_METAL
// Exercise the production kernel with a single unit at the same offset
// in two different blocks. The second block has just one live ring.
inline void check_separation(const Key &key) {
    paired::Layout l;
    Commitments c((width + 1) * D, l);
    SharedBuf<u32> w(size_t(c.n) * cols * 2, true);
    std::fill_n(w.p, w.n, 0);
    Data x(l.size, true);
    int stride = c.images.n / 2;
    w[0] = 1;
    c.send(key, w, x);
    c.check(key, w, x);
    vector<i32> image(x.p, x.p + stride);
    auto zero = [](int v) { return v == 0; };
    require(!std::all_of(image.begin(), image.end(), zero) &&
                std::all_of(x.p + stride, x.p + l.size, zero),
            "R36 first block");
    w[0] = 0;
    w[2 * width] = 1;
    c.send(key, w, x);
    c.check(key, w, x);
    require(std::all_of(x.p, x.p + stride, zero) &&
                std::equal(image.begin(), image.end(), x.p + stride),
            "R36 block separation");
}
#endif
} // namespace slot::blocks
