#define NOMINMAX
#define SLOT_WRITER
#include "gaussian.hpp"
#include <cuda.h>
#include <cinttypes>
#include <memory>
#include <map>
#include <random>
#include <utility>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

using Ptr = CUdeviceptr;
struct Page {
    u32 src, bytes, dst, length;
};
struct Section {
    int offset, count, width;
};
static Digest digest(const void *p, size_t n) {
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, p, n);
    Digest d;
    blake3_hasher_finalize(&h, d.data(), 32);
    return d;
}
struct Input {
    vector<u8> header, prefix, bytes;
    vector<Page> pages;
    array<Section, 14> table{};
    int length = 0;
    u64 slot = 0, steps = 0;
    Digest b3, sha, source;
    explicit Input(string name, bool stream, string directory = "") {
        auto read = [&](string ext, size_t limit) {
            if (!stream && ext != ".compact")
                return readfile(directory + name + ext);
            u32 len;
            if (stream) {
                check(fread(&len, 4, 1, stdin) == 1 && len <= limit, "stream length");
                vector<u8> part(len);
                check(fread(part.data(), 1, len, stdin) == len, "stream body");
                return part;
            }
            std::ifstream f(directory + name + ext, std::ios::binary | std::ios::ate);
            check(f.good() && f.tellg() > 0 && size_t(f.tellg()) <= limit, "private length");
            vector<u8> part(size_t(f.tellg()));
            f.seekg(0);
            check(bool(f.read((char *)part.data(), part.size())), "private file");
            return part;
        };
        header = read(".header", 193);
        prefix = read(".prefix", 16384);
        bytes = read(".compact", 100000000);
        check(header.size() == 193 && prefix.size() >= 4112 && !memcmp(prefix.data(), "SLPM60A1", 8),
              "public prefix");
        check(bytes.size() >= 152, "short private file");
        size_t left = bytes.size() - 32;
        const u8 *p = bytes.data();
        auto take = [&](size_t n) {
            check(left >= n, "short section");
            left -= n;
            auto q = p;
            p += n;
            return q;
        };
        source = digest(p, left);
        check(!memcmp(source.data(), p + left, 32) && !memcmp(take(8), "SLIN60A1", 8), "private digest");
        memcpy(&slot, take(8), 8);
        memcpy(&steps, take(8), 8);
        check(slot == std::stoull(name) && !memcmp(header.data(), &slot, 8), "slot");
        memcpy(b3.data(), take(32), 32);
        memcpy(sha.data(), take(32), 32);
        auto both = header;
        both.insert(both.end(), prefix.begin(), prefix.end());
        check(!memcmp(take(32), digest(both.data(), both.size()).data(), 32), "public/private join");
        const int width[] = {64, 4, 40, 8, 96, 20, 16, 192, 4, 32, 40, 12, 64, 1};
        const int cap[] = {550000, 550000, 160000, 1600,  64000, 4800000, 9600000,
                           64000,  576,    16000,  40000, 65536, 17000,   3000};
        for (int k = 0; k < 14; k++) {
            int n = read32(take(4)), s = read32(take(4)), m = read32(take(4));
            check(n > 0 && n <= cap[k] && s == width[k] && m == (n * s + 65535) / 65536,
                  "private table shape");
            table[k] = {length, n, s};
            auto sizes = take(4 * m);
            for (int j = 0; j < m; j++) {
                u32 len = read32(sizes + 4 * j), logical = std::min(65536, n * s - j * 65536);
                check(len && len <= logical, "compressed length");
                pages.push_back({u32(take(len) - bytes.data()), len, u32(length + j * 65536), logical});
            }
            length += (n * s + 127) & ~127;
        }
        bool big = slot == 482653434;
        check(!left && (big || slot == 482658242) && table[0].count == table[1].count &&
                  table[0].count == (big ? 547011 : 402135) && table[8].count == (big ? 557 : 533) &&
                  !(table[10].count & 1) && table[11].count == 65536,
              "capture profile");
    }
};

static void cu(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char *s = nullptr;
        cuGetErrorString(e, &s);
        throw std::runtime_error(s ? s : "CUDA");
    }
}
struct Device {
    CUcontext ctx;
    CUmodule module;
    std::map<string, CUfunction> kernels;
    vector<Ptr> owned;
    Device() {
        cu(cuInit(0));
        cu(cuDevicePrimaryCtxRetain(&ctx, 0));
        cu(cuCtxSetCurrent(ctx));
        cu(cuModuleLoad(&module, "panels.cubin"));
        char name[256];
        cu(cuDeviceGetName(name, sizeof name, 0));
        fprintf(stderr, "%s\n", name);
    }
    ~Device() {
        for (auto p : owned)
            cuMemFree(p);
        cuModuleUnload(module);
        cuDevicePrimaryCtxRelease(0);
    }
    Ptr alloc(size_t n) {
        Ptr p;
        cu(cuMemAlloc(&p, n));
        owned.push_back(p);
        return p;
    }
    template <class... T> void run(const char *name, int x, int y, int z, int threads, T... params) {
        auto &fn = kernels[name];
        if (!fn)
            cu(cuModuleGetFunction(&fn, module, name));
        void *args[] = {&params...};
        cu(cuLaunchKernel(fn, x, y, z, threads, 1, 1, 0, nullptr, args, nullptr));
    }
    template <class T> void upload(Ptr p, const vector<T> &x) {
        cu(cuMemcpyHtoD(p, x.data(), x.size() * sizeof(T)));
    }
    template <class T> void download(T *out, Ptr p, size_t n) { cu(cuMemcpyDtoH(out, p, n * sizeof(T))); }
};

using PolyImage = array<Ring, RANK>;
struct Trial {
    double lookup = 0, trace = 0, stage = 0, upload = 0, imma = 0, fold = 0, opening = 0;
    int tries = 0;
    array<int, 1024> delta{};
    array<u32, 576> counters{};
    vector<array<u64, 4>> fees;
    vector<i64> z;
    PolyImage image{};
    Digest root{};
};
struct Times {
    vector<std::pair<CUevent, double *>> marks;
    void mark(double *p = nullptr) {
        CUevent e;
        cu(cuEventCreate(&e, 0));
        cu(cuEventRecord(e, nullptr));
        marks.emplace_back(e, p);
    }
    void finish() {
        for (size_t i = 1; i < marks.size(); i++) {
            float elapsed;
            cu(cuEventElapsedTime(&elapsed, marks[i - 1].first, marks[i].first));
            if (marks[i].second)
                *marks[i].second += elapsed;
        }
    }
    ~Times() {
        for (auto [e, _] : marks)
            cuEventDestroy(e);
    }
};

struct GPU : Device {
    static constexpr int batch = 32, slice = 1 << 21, capacity = 1152;
    Ptr vz = alloc(batch * H);
    Ptr decoded = alloc(9600000 * 16), indices = alloc(9600000 * 16), events = alloc(10000000 * 40),
        challenges = alloc(19 * 8), fractions = alloc(40000 * 16), scratch = alloc(256 * 16);
    Ptr src = alloc(100000000), page = alloc(8192 * 16), data = alloc(400000000), cv = alloc(550000 * 32),
        bout = alloc(550000 * 64), sout = alloc(64000 * 32), delta = alloc(4096), bad = alloc(32),
        w = alloc(batch * slice), v = alloc(batch * slice), g = alloc(batch * 65536 * 4),
        y = alloc(batch * 65536 * 4), projection = alloc(512 * 8192), signs = alloc(capacity * 256 * 4),
        zn = alloc(capacity * 16), z = alloc(capacity * H), rot = alloc(capacity * H * 2),
        key = alloc(RANK * H * 8), out = alloc(capacity * IMG * 8 * 4);
    std::unique_ptr<Key60> a{new Key60};

    vector<int> planes = vector<int>(capacity * IMG * 8);
    vector<u64> masks = vector<u64>(512 * L);
    vector<int> alpha = vector<int>(capacity * 256);
    GPU() {
        fill_key(a.get());
        vector<u32> packed(RANK * L * 8 * 16);
        par(RANK * L, [&](int i) {
            Ring r = a->v[i / L][i % L];
            transform(&r, 1);
            for (int j = 0; j < 8; j++)
                for (int t = 0; t < 16; t++) {
                    u32 x = 0;
                    for (int h = 0; h < 4; h++)
                        x |= u32(u8(r.a[t * 4 + h] >> (8 * j))) << (8 * h);
                    packed[(i * 8 + j) * 16 + t] = x;
                }
        });
        upload(key, packed);
    }

    void process(Input &in, Trial &trial, bool self) {
        Times tm;
        Hash seed("slot/panel/v1");
        seed.put(entropy());
        seed.put(in.source);
        vector<int> index(256);
        std::iota(index.begin(), index.end(), 0);
        Coins draw("slot/signs", seed.digest());
        for (int b = 0; b < capacity; b++) {
            for (int k = 255; k > 0; k--)
                std::swap(index[k], index[draw.next() % (k + 1)]);
            for (int j = 0; j < 256; j++)
                alpha[256 * b + j] = (index[j] < 120) - (index[j] >= 136);
        }
        seed.fill(masks.data(), masks.size());
        vector<u64> coins(19);
        Coins lookup("slot/lookup", seed.digest());
        for (auto &x : coins)
            x = lookup.field();
        upload(challenges, coins);
        check(in.pages.size() <= 8192 && in.length <= 400000000, "private dimensions");
        tm.mark();
        cu(cuMemsetD8Async(zn, 0, capacity * 16, nullptr));
        upload(src, in.bytes);
        upload(page, in.pages);
        upload(projection, masks);
        upload(signs, alpha);
        cu(cuMemsetD8Async(bad, 0, 32, nullptr));
        cu(cuMemsetD8Async(delta, 0, 4096, nullptr));
        run("inflate", in.pages.size(), 1, 1, 32, src, data, page, bad);
        tm.mark(&trial.upload);
        u32 err = 0;
        download(&err, bad, 1);
        check(!err, "LZ4 decode");
        auto n = [&](int k) { return in.table[k].count; };
        auto ptr = [&](int k) { return data + in.table[k].offset; };
        run("chains", (n(2) + 127) / 128, 1, 1, 128, ptr(0), ptr(1), ptr(2), cv, n(2), n(0), bad);
        tm.mark(&trial.trace);
        int eventCount = in.slot == 482653434 ? 9959525 : 2324568;
        int panels = 0;
        for (int kind : {0, 4, 5, 6, 14, 7, 3, 8, 9, 10, 11, 12, 13}) {
            static constexpr int width[] = {592, 0, 0, 2, 672, 6, 4, 96, 1, 8, 10, 3, 16, 1, 10};
            int stride = width[kind], count = kind == 14 ? eventCount : n(kind) * (kind == 3 ? 512 : 1);
            if (kind == 14) {
                cu(cuMemsetD8Async(indices, 0, n(6) * 16, nullptr));
                run("intervals", (n(6) + 127) / 128, 1, 1, 128, decoded, n(6), indices, events, bad + 24,
                    bad);
                int blocks = (eventCount + n(10) / 2 + 65536 + 255) / 256;
                run("fractions", blocks, 1, 1, 256, events, eventCount, ptr(10), n(10) / 2, ptr(11),
                    challenges, fractions);
                Ptr a = fractions, b = scratch;
                while (blocks > 1) {
                    int next = (blocks + 255) / 256;
                    run("reduce_fractions", next, 1, 1, 256, a, blocks, b);
                    std::swap(a, b);
                    blocks = next;
                }
                tm.mark(&trial.lookup);
                u64 root[2];
                download(root, a, 2);
                u32 used;
                download(&used, bad + 24, 1);
                check(used == eventCount && !root[0] && root[1], "memory, account and byte LogUp");
                seed.put(root);
            }
            int per = batch * (slice / 4) / stride / 256 * 256;
            for (int base = 0; base < count; base += per) {
                int live = std::min(count - base, per);
                int bytes = ((live + 31) & ~31) * stride * 4;
                int m = (bytes + slice - 1) / slice;
                check(m <= batch && panels + m <= capacity, "panel cap");
                for (Ptr p : {w, v}) {
                    int off = live / 32 * 32 * stride * 4;
                    cu(cuMemsetD8Async(p + off, 0, m * slice - off, nullptr));
                }
                int grid = (live + 127) / 128;
                switch (kind) {
                case 0:
                    run("b3trace", grid, 1, 1, 128, ptr(0), ptr(1), cv, bout, w, v, base, live);
                    break;
                case 4:
                    run("shatrace", grid, 1, 1, 128, ptr(4), sout, w, v, base, live);
                    break;
                case 5:
                    run("runtrace", grid, 1, 1, 128, ptr(5), n(5), w, v, base, live, bad, bad + 8);
                    break;
                case 6:
                    run("memtrace", (grid + 255) / 256, 1, 1, 128, ptr(6), n(6), w, v, base, live, bad,
                        bad + 16, decoded);
                    break;
                case 14:
                    run("eventtrace", grid, 1, 1, 128, events, w, v, base, live, bad);
                    break;
                case 7:
                    run("multrace", grid, 1, 1, 128, ptr(7), w, v, base, live, bad);
                    break;
                case 3:
                    run("lattice", grid, 1, 1, 128, ptr(3), bout, cv, w, v, base, live, n(0), bad, delta);
                    break;
                default:
                    run("records", grid, 1, 1, 128, ptr(kind), w, v, base, live, kind, stride, bad);
                }
                tm.mark(&trial.trace);
                auto sign = signs + panels * 256 * 4, dst = z + panels * H;
                cu(cuMemsetD8Async(g, 0, m * 65536 * 4, nullptr));
                run("grambatch", 2 * m, 2, 16, 128, w, g, m);
                run("binbatch", 2 * m, 4, 1, 128, w, projection, y);
                run("foldbatch", 64, m, 1, 256, w, sign, dst);
                run("checks", m, 1, 1, 256, g, y, sign, dst, bad, zn + panels * 8);
                cu(cuMemsetD8Async(g, 0, m * 256 * 4, nullptr));
                run("bin_partial", (m + 15) / 16, 32, 32, 128, dst, projection, g, m);
                run("bincheck", m, 1, 1, 256, y, g, bad);
                if (kind == 0 || kind == 4) {
                    cu(cuMemsetD8Async(g, 0, m * 65536 * 4, nullptr));
                    run("grambatch", 2 * m, 2, 16, 128, v, g, m);
                    run("foldbatch", 64, m, 1, 256, v, sign, vz);
                    run("checks", m, 1, 1, 256, g, Ptr(0), sign, vz, bad, zn + (capacity + panels) * 8);
                }
                tm.mark(&trial.stage);
                panels += m;
            }
        }
        int padded = (panels + 15) & ~15;
        cu(cuMemsetD8Async(z + panels * H, 0, (padded - panels) * H, nullptr));
        run("rotations", padded * H / 256, 1, 1, 256, z, rot);
        run("image", padded / 16, 16, 5, 128, rot, key, out);
        tm.mark(&trial.imma);
        u64 status[3];
        download(status, bad, 3);
        if (status[0] || status[1] != in.steps || status[2] != (in.slot == 482653434 ? 9959525 : 2324568)) {
            fprintf(stderr, "flags=%" PRIu64 " steps=%" PRIu64 " events=%" PRIu64 "\n", status[0], status[1], status[2]);
            throw std::runtime_error("device row check");
        }
        download(trial.delta.data(), delta, 1024);
        download(trial.counters.data(), ptr(8), n(8));
        trial.fees.resize(n(8));
        download(trial.fees.data(), ptr(9), n(8));
        download(planes.data(), out, panels * IMG * 8);
        tm.finish();
        if (self) {
            vector<u8> tmp(n(0) * 64);
            download(tmp.data(), bout, tmp.size());
            check(digest(tmp.data(), tmp.size()) == in.b3, "BLAKE3 compression parity");
            tmp.resize(n(4) * 32);
            download(tmp.data(), sout, tmp.size());
            check(digest(tmp.data(), tmp.size()) == in.sha, "SHA-256 compression parity");
        }
        double t = now();
        vector<PolyImage> images(panels);
        par(panels, [&](int i) {
            for (int j = 0; j < RANK; j++) {
                auto &r = images[i][j];
                for (int d = 0; d < D; d++) {
                    auto p = planes.data() + ((i * RANK + j) * D + d) * 8;
                    i128 s = 0;
                    for (int k = 7; k >= 0; k--)
                        s = s * 256 + p[k];
                    r.a[d] = signed60(s);
                }
                transform(&r, 0);
            }
        });
        vector<u64> norms(2 * capacity);
        download(norms.data(), zn, norms.size());
        seed.bind(norms);
        seed.bind(images);
        trial.root = seed.digest();
        Seed challenge;
        memcpy(&challenge, &trial.root, 32);
        vector<array<i8, 64>> coeff(panels);
        vector<PolyImage> tmp(8);
        par(8, [&](int part) {
            for (int i = part; i < panels; i += 8) {
                unit_poly(challenge, i, coeff[i].data());
                Ring c;
                for (int j = 0; j < 64; j++)
                    c.a[j] = residue(coeff[i][j]);
                transform(&c, 0);
                for (int j = 0; j < RANK; j++)
                    ring_mac(&tmp[part][j], &images[i][j], &c);
            }
        });
        for (auto &a : tmp)
            for (int j = 0; j < RANK; j++)
                for (int k = 0; k < 64; k++)
                    trial.image[j].a[k] = addp(trial.image[j].a[k], a[j].a[k]);
        trial.z.resize(H);
        upload(w, coeff);
        run("coefficients", panels, 1, 1, 64, w, rot);
        cu(cuMemsetD8Async(v, 0, H * 4, nullptr));
        run("combine", H / 128, 16, 1, 128, z, rot, panels, v);
        vector<int> sums(H);
        download(sums.data(), v, H);
        std::copy(sums.begin(), sums.end(), trial.z.begin());
        vector<Ring> freq(WIDE / D);
        par(L, [&](int i) { freq[i] = ring_residues(trial.z.data() + i * 64); });
        PolyImage expected{};
        par(RANK, [&](int j) { key_row(a.get(), freq.data(), 0, j, &expected[j]); });
        check(!memcmp(&expected, &trial.image, sizeof expected), "PM60 folded image");
        trial.fold = now() - t;
        if (self)
            fprintf(stderr,
                    "%d panels: all compression states, norms, projections and rank-20 images agree\n",
                    panels);
    }
};

#include "response.hpp"

int main(int argc, char **argv) try {
    check(argc == 4 || argc == 5, "usage: slot60 SLOT TRIALS OUTPUT [stream|step]");
    bool stream = argc == 5 && string(argv[4]) == "stream";
    bool step = argc == 5 && string(argv[4]) == "step";
    check(argc == 4 || stream || step, "input mode");
#ifdef _WIN32
    if (stream)
        _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::unique_ptr<Input> cached;
    if (!stream && !step)
        cached = std::make_unique<Input>(argv[1], false);
    GPU gpu;
    for (int i = 0; i <= std::stoi(argv[2]); i++) {
        if (stream || step) {
            puts("READY");
            fflush(stdout);
            if (step)
                check(getchar() == '1', "replay synchronization");
            cached = std::make_unique<Input>(argv[1], stream, step ? "input/" : "");
        }
        Input &input = *cached;
        Trial trial;
        double t = now();
        gpu.process(input, trial, !i);
        double begin = now();
        auto proof = receipt::respond(input, trial, *gpu.a);
        trial.opening = now() - begin;
        string path = string(argv[3]) + "/" + argv[1] + "-" + std::to_string(i);
        writefile(path + ".header", input.header.data(), input.header.size());
        writefile(path + ".spliff", proof.data(), proof.size());
        printf("%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.3f,%zu\n", argv[1], i, trial.upload,
               trial.trace, trial.lookup, trial.stage, trial.imma, trial.fold, trial.opening, trial.tries,
               now() - t, proof.size());
        fflush(stdout);
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
