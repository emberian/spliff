#pragma once
#include "response.hpp"
#ifdef RV_METAL_PROVER
#include "device.hpp"
#endif

// A column commitment is itself a table in the next layer. Long tables
// are recursively bound before returning to the caller. Short tables
// have a blinded root of their own. No derived table leaves the prover.
namespace paired {
template <class A> struct Scratch {
    std::unique_ptr<FILE, decltype(&fclose)> file{nullptr, fclose};
    vector<A> mem;
    bool disk;
    explicit Scratch(bool d) : disk(d) {}
#ifdef RV_METAL_PROVER
    std::unique_ptr<::Shared<A>> resident;
    Buf buffer(size_t n) {
        require(!disk && ::gpu, "device grid");
        if (!resident || resident->n < n) {
            // The first large request reserves the entire known grid.
            // Rounding it to a power of two can waste half a GiB.
            size_t capacity = !resident && n > 64 * H ? n : std::max<size_t>(H, std::bit_ceil(n));
            auto next = std::make_unique<::Shared<A>>(capacity);
            if (resident) {
#ifdef RV_DISCRETE
                next->b->prepare(false);
                driver(cuMemcpyDtoDAsync(next->b->device, resident->b->device, resident->size(), nullptr));
#else
                memcpy(next->p, resident->p, resident->size());
#endif
            }
            resident = std::move(next);
        }
        return resident->b;
    }
#endif
    void io(bool write, size_t i, A *v, size_t n) {
        if (!disk) {
#ifdef RV_METAL_PROVER
            if (::gpu && std::is_same_v<A, i16>) {
                if (write)
                    buffer(i + n);
                require(resident && resident->n >= i + n, "device scratch extent");
                if (write) {
                    std::copy_n(v, n, resident->p + i);
#ifdef RV_DISCRETE
                    resident->b->upload(i * sizeof(A), n * sizeof(A));
#endif
                } else {
#ifdef RV_DISCRETE
                    resident->b->copy(i * sizeof(A), n * sizeof(A));
#endif
                    std::copy_n(resident->p + i, n, v);
                }
                return;
            }
#endif
            if (write && i + n > mem.size())
                mem.resize(i + n);
            require(i + n <= mem.size(), "scratch extent");
            if (write)
                std::copy_n(v, n, mem.data() + i);
            else
                std::copy_n(mem.data() + i, n, v);
            return;
        }
        if (!file) {
            file.reset(tmpfile());
            require(bool(file), "private scratch");
        }
        auto p = reinterpret_cast<char *>(v);
        size_t len = n * sizeof(A), offset = i * sizeof(A);
        while (len) {
            ssize_t k = write ? pwrite(fileno(file.get()), p, len, offset)
                              : pread(fileno(file.get()), p, len, offset);
            if (k < 0 && errno == EINTR)
                continue;
            require(k > 0, "scratch I/O");
            len -= k;
            p += k;
            offset += k;
        }
    }
    void clear() {
#ifdef RV_METAL_PROVER
        resident.reset();
#endif
        file.reset();
        vector<A>().swap(mem);
    }
};
inline int dimension(size_t n) {
    require(n > 1 && n <= (1ULL << maxVariables), "opening dimension");
    return std::bit_width(n - 1);
}
inline void sendRound(Wire &w, Messages &sc, Round msg) {
    if (w.prove) {
        sc.submit(msg);
        auto r = sc.rounds.back();
        w.field(r.at0);
        w.field(r.leading);
    } else {
        w.field(msg.at0);
        w.field(msg.leading);
        msg.at1 = sc.claim - msg.at0;
        sc.rounds.push_back(msg);
        sc.submit({});
    }
}
#ifdef RV_METAL_PROVER
} // namespace paired
#include "rounds.hpp"
namespace paired {
#endif
inline F openRounds(Wire &w, Messages &sc, size_t n, bool disk, const auto &load, Pair *full = nullptr,
                    bool implicitClaim = false) {
    int dim = dimension(n);
    if (!w.prove) {
        for (int i = 0; i < dim; ++i)
            sendRound(w, sc, {});
        return {};
    }
#ifdef RV_METAL_PROVER
    if (::gpu && full && !disk) {
        *full = device::Rounds(w, sc, n).product(n, load);
        return {};
    }
#endif
    // Keep a bounded window in RAM. The first pass reads packed digits
    // and forms both factors. Each subsequent pass halves the file.
    constexpr size_t chunk = 65536, step = 1024;
    vector<Pair> v(chunk), small(chunk / 2);
    Scratch<Pair> tail(disk);
    if (!disk)
        tail.mem.reserve(n + 1);
    for (int d = 0; d < dim; ++d) {
        size_t width = chunk / 2;
        Round msg{};
        for (size_t i = 0; i < n; i += width) {
            size_t count = std::min(width, n - i);
            if (!d) {
                load(i, span(v).first(count));
            } else {
                size_t m = 2 * count;
                tail.io(false, 2 * i, v.data(), m);
            }
            array<Round, chunk / step> part{};
            par_for((count + step - 1) / step, [&](int t) {
                Round a{};
                for (size_t j = step * t; j < std::min(count, (t + 1) * step); j += 2) {
                    auto get = [&](size_t k) {
                        if (k >= count)
                            return Pair{};
                        if (!d)
                            return v[k];
                        auto x = v[2 * k];
                        return x + (v[2 * k + 1] - x) * sc.r.back();
                    };
                    auto x = get(j), y = get(j + 1);
                    if (d) {
                        small[j] = x;
                        small[j + 1] = y;
                    }
                    a = add(a, products(x, y));
                }
                part[t] = a;
            });
            for (auto &v : part)
                msg = add(msg, v);
            if (!d) {
                if (count & 1)
                    v[count] = {};
                tail.io(true, i, v.data(), count + (count & 1));
            } else
                tail.io(true, i, small.data(), count + (count & 1));
        }
        if (!d && !full) {
            // Send the actual initial sum. The independent reader derives
            // the required value from its public equations. This also
            // enables complete negative transcripts in the fault harness.
            auto actual = msg.at0 + msg.at1;
            w.consistent &= sc.claim == actual;
            sc.claim = actual;
            if (!implicitClaim) w.field(sc.claim);
            sc.tr.h.put(sc.claim);
        }
        sendRound(w, sc, msg);
        n = (n + 1) / 2;
    }
    Pair end[2];
    tail.io(false, 0, end, 2);
    auto p = end[0] + (end[1] - end[0]) * sc.r.back();
    if (full) {
        *full = p;
        return {};
    }
    require(p.prod() + sc.mask.eval_at_point(sc.r) == sc.claim, "opening terminal");
    return p.x;
}
#ifdef RV_CPU_ONLY
#include "cpu_rounds.hpp"
#endif
#ifdef RV_RUNS
} // namespace paired
#include "tucked.hpp"
namespace paired {
#endif
struct Grid {
    Scratch<i16> data;
    size_t n = 0;
    int fixed = 0;
    struct Root {
        Section s;
        int id;
        Values value;
    };
    vector<Root> roots;
    vector<Section> commitments;
    explicit Grid(bool d = false) : data(d) {}
    Section take(int count, int planes = limbs) {
        require(count > 0 && count <= INT_MAX - D && planes > 0 && planes <= limbs, "grid section");
        Section s{n, rings(count) * D, planes};
        n += s.len();
        require(n <= (1ULL << maxVariables), "grid capacity");
        return s;
    }
    void put(size_t off, span<const i32> v) {
        vector<i16> tmp(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            tmp[i] = i16(v[i]);
            require(tmp[i] == v[i], "short coefficient");
        }
        data.io(true, off, tmp.data(), tmp.size());
    }
    void set(Section s, span<const u64> u) {
        require(u.size() <= size_t(s.n), "long input");
        vector<i32> a(s.len());
        digits(a.data(), u, s.d);
        put(s.off, a);
    }
    void fields(Section s, span<const F> v) {
        set(s, {reinterpret_cast<const u64 *>(v.data()), v.size() * extensionDegree});
    }
    void pad(int h) {
        size_t p = (h - n % h) % h;
        if (p) {
#ifdef RV_DISCRETE
            if (::gpu && !data.disk)
                data.buffer(n+p)->zero(n*sizeof(i16), p*sizeof(i16));
            else
#endif
            {
                vector<i16> zeros(p);
                data.io(true, n, zeros.data(), p);
            }
            n += p;
        }
    }
    void openRoots(System &eq) const {
        for (auto &root : roots) {
            Matrix key(splitRank, root.s.n / D);
            key.expand(root.id);
            auto u = eq.random(splitRank * D);
            vector<FR> f(splitRank);
            DotFp3 dot;
            for (int i = 0; i < splitRank * D; ++i)
                dot.add(u[i], root.value[i]);
            eq.rhs = eq.rhs + dot.sum();
            for (int j = 0; j < splitRank; ++j)
                f[j] = spectra(u.data() + j * D);
            eq.key(root.s, key, f);
        }
    }
};
// Preserve the exact quinary byte stream of Fold while parallelizing
// the independent transforms of a long list of columns.
struct Reset {
    vector<Ring> f;
    Reset(int count, Hash h) : f(count) {
        vector<u8> raw(size_t(count) * D * 2);
        constexpr int chunk = 32768;
        par_for(ceildiv(raw.size(), chunk), [&](int i) {
            size_t start = size_t(i) * chunk;
            h.get(raw.data() + start, std::min<size_t>(chunk, raw.size() - start), start);
        });
        size_t n = 0;
        for (auto v : raw)
            if (v != 255) {
                raw[n++] = v;
                if (n == size_t(count) * D)
                    break;
            }
        require(n == size_t(count) * D, "quinary challenge");
        par_for(count, [&](int j) {
            Poly p;
            for (int k = 0; k < D; ++k)
                p[k] = signedField(int(raw[j * D + k] % 5) - 2);
            f[j] = fft(p);
        });
        // Preserve the sequential draw order even on a rejected ring.
        for (const auto &ring : f)
            if (!Fold::unit(ring)) {
                f = Fold(count, h).f;
                return;
            }
    }
};
inline void contractColumns(Point &p, Section s, span<const Ring> c, span<const FR> f,
                            span<const F> constant = {}) {
    int h = f.size();
    vector<FR> dual(h);
    for (int i = 0; i < h; ++i)
        dual[i] = p.dual(f[i]);
    int count = std::min(64, ceildiv(c.size(), 32));
    Weights part(count);
    par_for(count, [&](int t) {
        F sum{};
        for (int j = c.size() * t / count; j < int(c.size() * (t + 1) / count); ++j) {
            for (int i = 0; i < h; ++i) {
                auto v = Point::dot(c[j], dual[i]);
                if (!constant.empty())
                    v = v - basis(constant[j], i) * p.lo[0];
                sum = sum + p.scale(s, j * h + i) * v;
            }
        }
        part[t] = sum;
    });
    for (auto x : part)
        p.value = p.value - x;
}
#ifdef RV_METAL_PROVER
inline void deviceHom(System &eq, Section s, span<const Ring> c, span<const FR> f, span<const F> col={}) {
    auto keys=std::make_shared<::Shared<FR>>(f.size());
    auto challenges=std::make_shared<::Shared<Ring>>(c.size());
    auto bias=std::make_shared<::Shared<F>>(f.size()*c.size());
    std::copy(f.begin(),f.end(),keys->p);
    std::copy(c.begin(),c.end(),challenges->p);
    if(!col.empty()) {
        require(f.size()==3 && col.size()>=c.size(),"homogeneous bias");
        for(size_t i=0;i<c.size();++i)
            for(int j=0;j<3;j++) (*bias)[i*3+j]=basis(col[i],j);
    } else std::fill_n(bias->p,bias->n,F{});
    s = eq.local(s);
    eq.deviceTerms.push_back({s,[=](Buf q){
        ::Batch b;
        b.run("rv_hom",ceildiv(s.n/D,4),1,1,128,
              {*keys,*challenges,*bias,device::tw(),q},
              {u32(keys->n),u32(s.off),u32(s.n/D),u32(s.d)});
        b.wait();
    }});
}
#endif
inline void hom(System &eq, Section s, span<const Ring> c, span<const FR> f) {
    int h = f.size();
    require(s.n == int(c.size()) * h * D, "commitment count");
#ifdef RV_METAL_PROVER
    if (eq.deviceLinear) return deviceHom(eq,s,c,f);
#endif
    if (auto p = eq.point) {
        contractColumns(*p, s, c, f);
    } else {
        eq.ringsOf(s, [c, h, f = vector<FR>(f.begin(), f.end())](int i, F *v) {
            FR z{};
            mac(z, c[i / h], f[i % h], true);
            decode(z, v);
            for (int j = 0; j < D; ++j)
                v[j] = F{} - v[j];
        });
    }
}
inline vector<FR> spectraOf(System &eq, int n) {
    vector<FR> v(n);
    for (auto &f : v)
        f = spectra(eq.random(D).data());
    return v;
}
inline void evals(System &eq, Section e, span<const Ring> c, span<const F> col, span<const FR> eta) {
    if (eq.point)
        return contractColumns(*eq.point, e, c, eta, col);
#ifdef RV_METAL_PROVER
    if (eq.deviceLinear) return deviceHom(eq,e,c,eta,col);
#endif
    hom(eq, e, c, eta);
    eq.ringsOf(e, [v = Weights(col.begin(), col.begin() + c.size())](int i, F *x) {
        x[0] = basis(v[i / extensionDegree], i % extensionDegree);
    });
}
// q for this row is the transpose of the evaluation map. The same 64
// low coefficients apply in every ring, so a tensor never expands online.
inline void rowTerm(System &eq, Section z, const array<FR, extensionDegree> &eta, const Weights &row) {
    if (auto p = eq.point) {
        auto v = p->dualRow(eta);
        F sum{};
        for (int i = 0; i < z.n / D; ++i)
            sum = sum + p->scale(z, i) * Point::rowDot(row.data() + D * i, v);
        p->value = p->value + sum;
    } else {
        eq.ringsOf(z, [eta, &row](int i, F *v) {
            auto y = spectra(row.data() + i * D);
            FR r{};
            for (int k = 0; k < extensionDegree; ++k)
                mac(r, y[k], eta[k]);
            decode(r, v);
        });
    }
}
inline array<FR, extensionDegree> randomEta(System &eq) {
    array<FR, extensionDegree> r;
    for (auto &x : r)
        x = spectra(eq.random(D).data());
    return r;
}
struct Cascade {
    Wire &w;
    Transcript tr;
    bool disk;
    // One more rank-20 split keeps the terminal grid within the
    // bounded prefix profile for long traces. Its choice is public.
#ifdef RV_RUNS
    static constexpr int maxDepth = std::size(longHeights);
#else
    static constexpr int maxDepth = depth;
#endif
    int levels = depth;
    Grid level[maxDepth + 1];
    int seq = 0;
#ifdef RV_RUNS
    tucked::Opening opening;
#endif
    // A hop needs the preceding public evaluation only as the scalar
    // coefficient of the interpolation term. Compute affine functions
    // in parallel, then compose them in transcript order.
    array<std::function<Pair()>, maxDepth> jobs;
    array<F, maxDepth> evaluation{};
    void compute() {
        array<Pair, maxDepth> forms;
        array<std::exception_ptr, maxDepth> errors{};
        par_for(levels, [&](int i) {
            try {
                forms[i] = jobs[i]();
            } catch (...) {
                errors[i] = std::current_exception();
            }
        });
        F x{};
        for (int i = 0; i < levels; ++i) {
            if (errors[i])
                std::rethrow_exception(errors[i]);
            evaluation[i] = x = forms[i].x + forms[i].y * x;
        }
    }
    // Contract state commitments can be regenerated by the state owner.
    // Only these two subtrees have deterministic, state-derived coins.
    const Digest *stateSeed = nullptr;
    Cascade(Wire &w, Digest statement, bool disk = false, int blocks = 0) : w(w), disk(disk) {
        tr.h.put("spliff/private-blocks/v1");
        tr.h.put(statement);
#ifdef RV_RUNS
        if (blocks > 24) {
            levels = maxDepth;
            tr.h.put(longHeights);
        } else
#endif
            tr.h.put(splitHeights);
        tr.h.put(splitRank);
#ifdef RV_RUNS
        opening.parameters(tr);
#endif
        for (auto &g : level)
            g.data.disk = disk;
    }
    int heightsAt(int i) const {
#ifdef RV_RUNS
        if (levels == maxDepth)
            return longHeights[i];
#endif
        return splitHeights[i];
    }
    void seal(int i, size_t start, LibraMaskFp3 *mask = nullptr) {
        auto &g = level[i];
#ifdef RV_RUNS
        if (i == levels) {
            opening.seal(w, tr, g, start, false);
            return;
        }
#else
        if (!mask && (g.n - start <= 16384 || i == levels)) {
            auto b = g.take(splitBlind, 1);
            int count = int(g.n - start);

            auto &root =
                g.roots.emplace_back(Grid::Root{{start, count, 1}, 1024 + seq++, Values(splitRank * D)});
            if (w.prove) {
                Matrix a(splitRank, count / D);
                a.expand(root.id);
                vector<i32> r(splitBlind);
                if (stateSeed) {
                    Hash h("spliff/state/blind/v1");
                    h.put(*stateSeed);
                    vector<i16> v(splitBlind);
                    h.get(v.data(), splitBlind * 2);
                    std::copy(v.begin(), v.end(), r.begin());
                } else
                    randomDigits(r.data(), splitBlind);
                g.put(b.off, r);
                vector<i16> x(count);
                g.data.io(false, start, x.data(), count);
                root.value = image(a, x.data());
            }
            w.values(root.value);
            absorb(tr, root.value);
            return;
        }
#endif
        int h = heightsAt(i);
        if (w.prove)
            g.pad(h);
        else
            g.n = (g.n + h - 1) / h * h;
        int cols = g.n / h, m = cols - g.fixed;
        require(m > 0, "empty grid commitment");
        auto &next = level[i + 1];
        auto t = next.take(m * splitRank * D);
        g.commitments.push_back(t);
        if (w.prove) {
            Span lap("hop.image");
#ifdef RV_RUNS
            auto &a = publicMatrix(256 + i, splitRank, h / D);
#else
            Matrix a(splitRank, h / D);
            a.expand(256 + i);
#endif
#ifdef RV_METAL_PROVER
            if (::gpu && !disk && splitRank == 20) {
                device::image(g.data.buffer(g.n), size_t(g.fixed) * h, a, next.data.buffer(next.n), t);
            } else
#endif
            {
                vector<i16> x(h);
                for (int j = 0; j < m; ++j) {
                    g.data.io(false, size_t(j + g.fixed) * h, x.data(), h);
                    next.set(t.sub(j * splitRank * D, splitRank * D), image(a, x.data()));
                }
            }
        }
        g.fixed = cols;
        if (mask) {
            int dim = dimension(g.n);
            auto lib = next.take(dim * 2 * extensionDegree);
            if (w.prove) {
                Span lap("hop.mask");
                *mask = LibraMaskFp3(dim, os_urandom_32());
                Weights u;
                for (auto &c : mask->coeffs) {
                    c[0] = (F{} - c[1] - c[2]).times((P + 1) / 2);
                    u.push_back(c[1]);
                    u.push_back(c[2]);
                }
                next.fields(lib, u);
            }
        }
        seal(i + 1, t.off);
    }
    void descend(int i, const Equations &equations) {
        auto &g = level[i];
        if (i == levels) {
#ifdef RV_RUNS
            if (!w.prove)
                compute();
            opening.seal(w, tr, g, opening.bound, true);
            opening.finish(w, tr, equations);
#else
            Data x(w.prove ? g.n : 0);
            if (w.prove) {
                vector<i16> v(g.n);
                g.data.io(false, 0, v.data(), g.n);
                std::copy(v.begin(), v.end(), x.p);
            }
            if (!w.prove)
                compute();
            Keys keys;
            terminal(keys, w, tr, x, g.n, [&](System &eq) {
                g.openRoots(eq);
                equations(eq);
            });
#endif
            return;
        }
        int h = heightsAt(i);
        auto &next = level[i + 1];
        LibraMaskFp3 mask;
        seal(i, 0, &mask);
        int m = g.fixed, dim = dimension(g.n);
        Span::mark("grid.n", g.n);
        Span::mark("grid.cols", m);
        Section lib{g.commitments.back().off + g.commitments.back().len(), rings(dim * 2 * extensionDegree) * D, limbs};
        Messages sc(tr, mask, w.prove);
        Transcript before = tr;
        F qr{};
        if (w.prove) {
            System eq(tr);
#ifdef RV_METAL_PROVER
            eq.deviceLinear=::gpu && !disk && g.n>=16384 && g.n<=INT_MAX;
#endif
            g.openRoots(eq);
            {
                Span lap("hop.equations");
                equations(eq);
            }
            Span lap("hop.rounds");
#ifdef RV_METAL_PROVER
            std::sort(eq.deviceTerms.begin(),eq.deviceTerms.end(),
                      [](auto &a,auto &b){return a.s.off<b.s.off;});
#endif
            sc.claim = eq.rhs;
#ifdef RV_CPU_ONLY
            if (eq.omitted())
                qr = hostRepeated(w, sc, g.n, g.data.mem.data(), eq);
            else
#endif
#ifdef RV_METAL_PROVER
            if (::gpu && !disk && g.n >= 16384 && g.n <= INT_MAX)
                qr = device::Rounds(w, sc, eq.omitted() ? g.n - eq.omitted() : g.n / 2)
                         .linear(g.n, g.data.buffer(g.n), eq);
            else
#endif
            {
                vector<i16> v(H);
                vector<F> q(H);
                qr = openRounds(w, sc, g.n, disk, [&](size_t offset, span<Pair> p) {
                    g.data.io(false, offset, v.data(), p.size());
                    eq.fill(offset, span(q).first(p.size()));
                    for (size_t j = 0; j < p.size(); ++j)
                        p[j] = {q[j], F::from(v[j])};
                });
            }
        } else {
            w.field(sc.claim);
            auto initial = sc.claim;
            tr.h.put(initial);
            for (int j = 0; j < dim; ++j)
                sendRound(w, sc, {});
            jobs[i] = [&, initial]() {
                Point pt(sc.r);
                System eq(before, &pt);
                g.openRoots(eq);
                equations(eq);
                require(initial == eq.rhs, "linear initial claim");
                return Pair{pt.value, pt.slope};
            };
        }
        Span::mark("wire.hop", w.pos);
        // The expanded row tensor is needed only by host equation fills.
        Weights row;
        auto col = build_eq_fp3(span(sc.r).subspan(lg(h)));
        auto e = next.take(m * extensionDegree * D);
#ifdef RV_METAL_PROVER
        std::shared_ptr<::Shared<Ring>> rowKey;
#endif
        if (w.prove) {
            Span lap("hop.row");
#ifdef RV_METAL_PROVER
            if (::gpu && !disk) {
                auto r = span(sc.r).first(lg(h));
                rowKey = device::rows(g.data.buffer(g.n), build_eq_fp3(r.first(6)), build_eq_fp3(r.subspan(6)),
                                      next.data.buffer(next.n), e);
            } else
#endif
            {
                row = build_eq_fp3(span(sc.r).first(lg(h)));
                Matrix a(extensionDegree, h / D);
                par_for(a.n, [&](int j) {
                    auto y = spectra(row.data() + j * D);
                    for (int u = 0; u < extensionDegree; ++u)
                        a.a[u * a.n + j] = adjointRing(y[u]);
                });
                vector<i16> x(h);
                for (int j = 0; j < m; ++j) {
                    g.data.io(false, size_t(j) * h, x.data(), h);
                    next.set(e.sub(j * extensionDegree * D, extensionDegree * D), image(a, x.data()));
                }
            }
        }
        seal(i + 1, e.off);
        auto seed = tr.draw("spliff/outer/reset/v1");
        std::unique_ptr<Reset> beta;
        if (w.prove) {
            Span lap("hop.challenge");
            beta = std::make_unique<Reset>(m, seed);
        }
        auto z = next.take(h, 2);
        if (w.prove) {
            Span lap("hop.fold");
#ifdef RV_METAL_PROVER
            if (::gpu && !disk) {
                device::matrix("rv_reset", g.data.buffer(g.n), device::tw(), beta->f,
                               next.data.buffer(next.n), z, m, 1, h / D);
            } else
#endif
            {
                vector<i16> x(h);
                vector<Ring> acc(h / D);
                for (int j = 0; j < m; ++j) {
                    g.data.io(false, size_t(j) * h, x.data(), h);
                    par_for(h / D, [&](int b) {
                        Poly r;
                        for (int k = 0; k < D; ++k)
                            r[k] = signedField(x[b * D + k]);
                        mac(acc[b], fft(r), beta->f[j]);
                    });
                }
                Values v(h);
                for (int j = 0; j < h / D; ++j) {
                    auto a = ifft(acc[j]);
                    for (int k = 0; k < D; ++k)
                        v[j * D + k] = a[k] > P / 2 ? a[k] - P : a[k];
                }
                next.set(z, v);
            }
            g.data.clear();
        }
        descend(i + 1, [&](System &eq) {
            if (!w.prove)
                beta = std::make_unique<Reset>(m, seed);
            bool deviceWeights = false;
#ifdef RV_METAL_PROVER
            deviceWeights = eq.deviceLinear && rowKey;
#endif
            if (!eq.point && !deviceWeights && row.empty())
                row = build_eq_fp3(span(sc.r).first(lg(h)));
            auto rho = eq.rng.field();
            eq.rhs = eq.rhs + rho * sc.claim;
            for (int j = 0; j < dim; ++j) {
                auto r = sc.r[j], half = F::from((P + 1) / 2);
                eq.ext(lib, j * 2, rho * (r - half));
                eq.ext(lib, j * 2 + 1, rho * (r * r - half));
            }
            std::optional<Span> part;
            part.emplace("eqN.hom");
            auto f = spectraOf(eq, splitRank);
            int start = 0;
            for (auto t : g.commitments) {
                int count = t.n / (splitRank * D);
                hom(eq, t, span(beta->f).subspan(start, count), f);
                start += count;
            }
            require(start == m, "missing commitment");
#ifdef RV_RUNS
            auto &a = publicMatrix(256 + i, splitRank, h / D);
#else
            Matrix a(splitRank, h / D);
            a.expand(256 + i);
#endif
            part.emplace("eqN.key");
            if (!deviceWeights)
                eq.key(z, a, f);
            part.emplace("eqN.evals");
            auto eta = randomEta(eq);
#ifdef RV_METAL_PROVER
            if (deviceWeights) {
                auto keys = std::make_shared<::Shared<FR>>(f.size());
                auto adjoint = std::make_shared<::Shared<FR>>(3);
                std::copy(f.begin(), f.end(), keys->p);
                std::copy(eta.begin(), eta.end(), adjoint->p);
                Buf key = device::keyBuffer({a.a.p, a.a.n});
                eq.deviceTerms.push_back({z, [=](Buf q) {
                    ::Batch b;
                    b.run("rv_zterm", ceildiv(z.n / D * 32, 128), 1, 1, 128,
                          {key, *keys, *rowKey, *adjoint, device::tw(), q},
                          {u32(z.n / D), u32(z.off), u32(z.d), u32(splitRank)});
                    b.wait();
                }});
            }
#endif
            if (auto p = eq.point) {
                hom(eq, e, beta->f, eta);
                F coefficient{};
                for (int j = 0; j < m; ++j) {
                    F t{};
                    for (int u = 0; u < extensionDegree; ++u)
                        t = t + p->scale(e, extensionDegree * j + u) * basis(col[j], u);
                    coefficient = coefficient + t;
                }
                p->slope = p->lo[0] * rho * coefficient;
            } else {
                F factor = (w.prove ? qr : evaluation[i]) * rho;
                for (auto &x : col)
                    x = x * factor;
                evals(eq, e, beta->f, col, eta);
            }
            if (auto p = eq.point) {
                // The row equality tensor factors over the 64 coefficients
                // and the ring index. Contract the same adjoint only once
                // for each basis element of Fp3.
                auto r = span(sc.r).first(lg(h));
                auto low = build_eq_fp3(r.first(6)), high = build_eq_fp3(r.subspan(6));
                auto dual = p->dualRow(eta);
                F table[extensionDegree];
                for (int j = 0; j < extensionDegree; ++j) {
                    F v[D];
                    for (int k = 0; k < D; ++k)
                        v[k] = basis(low[k], j);
                    table[j] = Point::rowDot(v, dual);
                }
                F sum{};
                for (int j = 0; j < h / D; ++j) {
                    auto a = high[j];
                    sum = sum +
                          p->scale(z, j) * linearComponents(table, a);
                }
                p->value = p->value + sum;
            } else if (!deviceWeights)
                rowTerm(eq, z, eta, row);
        });
    }
};
} // namespace paired
