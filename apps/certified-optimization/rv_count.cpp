// Count retired guest instructions, including the entry wrapper and final
// return. Only opcodes used by these three freestanding binaries are needed.
#include "fixtures.hpp"
#include <cstring>
#include <fstream>
#include <numeric>
#include <dispatch/dispatch.h>
using namespace opt;
using u64 = uint64_t;
using i64 = int64_t;
using u32 = uint32_t;
using i32 = int32_t;
using u8 = uint8_t;
static_assert(std::endian::native == std::endian::little && sizeof(int) == 4);

struct Machine {
    static constexpr unsigned entry = 4096, input = 16384, output = 17408, limit = 32768;
    u8 mem[limit];
    u64 x[32];
    u32 pc, end;
    template <class U> U read(u64 addr) const {
        REQUIRE(addr <= limit - sizeof(U) && !(addr % sizeof(U)));
        U u;
        memcpy(&u, mem + addr, sizeof(U));
        return u;
    }
    template <class U> void write(u64 addr, U y) {
        REQUIRE(addr >= output && addr <= limit - sizeof(U) && !(addr % sizeof(U)));
        memcpy(mem + addr, &y, sizeof(U));
    }
    explicit Machine(const vector<u8> &code) {
        end = entry + code.size();
        REQUIRE(end < input);
        memset(mem, 0, input);
        memcpy(mem + entry, code.data(), code.size());
    }
    u32 count = 0, loads = 0, stores = 0, branches = 0, muls = 0;
    void step() {
        REQUIRE(pc >= entry && pc + 4 <= end && !(pc % 4));
        u32 ins = read<u32>(pc), rd = ins >> 7 & 31, f = ins >> 12 & 7, hi = ins >> 25;
        u64 a = x[ins >> 15 & 31], b = x[ins >> 20 & 31], imm = i32(ins) >> 20;
        u32 next = pc + 4;
        switch (ins & 127) {
        case 0x37:
            x[rd] = i32(ins & ~4095u);
            break;
        case 0x17:
            x[rd] = u64(pc) + i32(ins & ~4095u);
            break;
        case 0x6f: {
            i32 d = (i32(ins) >> 31) * 1048576 | (ins & 0xff000) | ((ins >> 20 & 1) << 11) |
                    ((ins >> 21 & 1023) << 1);
            x[rd] = next;
            next = pc + d;
            break;
        }
        case 0x67:
            REQUIRE(!f);
            x[rd] = next;
            next = (a + imm) & ~1ULL;
            break;
        case 0x63: {
            branches++;
            i32 d = (i32(ins) >> 31) * 4096 | ((ins >> 7 & 1) << 11) | ((ins >> 25 & 63) << 5) |
                    ((ins >> 8 & 15) << 1);
            bool take;
            switch (f) {
            case 0:
                take = a == b;
                break;
            case 1:
                take = a != b;
                break;
            case 4:
                take = i64(a) < i64(b);
                break;
            case 5:
                take = i64(a) >= i64(b);
                break;
            case 6:
                take = a < b;
                break;
            case 7:
                take = a >= b;
                break;
            default:
                REQUIRE(false);
            }
            if (take)
                next = pc + d;
            break;
        }
        case 0x03:
            loads++;
            if (f == 2)
                x[rd] = read<i32>(a + imm);
            else if (f == 3)
                x[rd] = read<u64>(a + imm);
            else if (f == 4)
                x[rd] = read<u8>(a + imm);
            else if (f == 6)
                x[rd] = read<u32>(a + imm);
            else
                REQUIRE(false);
            break;
        case 0x23: {
            stores++;
            u64 dst = a + ((i32(ins) >> 25) * 32 + int(rd));
            if (f == 2)
                write<u32>(dst, b);
            else if (f == 3)
                write<u64>(dst, b);
            else
                REQUIRE(false);
            break;
        }
        case 0x13:
            switch (f) {
            case 0:
                x[rd] = a + imm;
                break;
            case 1:
                REQUIRE(hi < 2);
                x[rd] = a << (imm & 63);
                break;
            case 2:
                x[rd] = i64(a) < i64(imm);
                break;
            case 3:
                x[rd] = a < imm;
                break;
            case 4:
                x[rd] = a ^ imm;
                break;
            case 5:
                REQUIRE(hi < 2);
                x[rd] = a >> (imm & 63);
                break;
            case 6:
                x[rd] = a | imm;
                break;
            case 7:
                x[rd] = a & imm;
                break;
            }
            break;
        case 0x1b:
            if (!f)
                x[rd] = i32(a + imm);
            else if (f == 5 && hi == 0)
                x[rd] = i32(u32(a) >> (imm & 31));
            else if (f == 1 && hi == 0)
                x[rd] = i32(a << (imm & 31));
            else
                REQUIRE(false);
            break;
        case 0x33:
            if (hi == 1 && !f) {
                muls++;
                x[rd] = a * b;
            } else if (hi == 32 && !f)
                x[rd] = a - b;
            else {
                REQUIRE(hi == 0);
                switch (f) {
                case 0:
                    x[rd] = a + b;
                    break;
                case 1:
                    x[rd] = a << (b & 63);
                    break;
                case 2:
                    x[rd] = i64(a) < i64(b);
                    break;
                case 3:
                    x[rd] = a < b;
                    break;
                case 4:
                    x[rd] = a ^ b;
                    break;
                case 5:
                    x[rd] = a >> (b & 63);
                    break;
                case 6:
                    x[rd] = a | b;
                    break;
                case 7:
                    x[rd] = a & b;
                    break;
                }
            }
            break;
        case 0x3b:
            if (!f && hi == 32)
                x[rd] = i32(a - b);
            else if (!f && !hi)
                x[rd] = i32(a + b);
            else if (f == 1 && !hi)
                x[rd] = i32(a << (b & 31));
            else
                REQUIRE(false);
            break;
        default:
            REQUIRE(false);
        }
        x[0] = 0;
        pc = next;
        ++count;
    }
    template <class In, class Out> void run(const In &in, const Out &want) {
        static_assert(sizeof(in) <= output - input && sizeof(want) <= 1024);
        memset(mem + input, 0xa5, limit - input);
        memcpy(mem + input, &in, sizeof(in));
        memset(x, 0, sizeof(x));
        x[2] = limit;
        x[10] = input;
        x[11] = output;
        pc = entry;
        count = loads = stores = branches = muls = 0;
        while (pc) {
            REQUIRE(count < 10000000);
            step();
        }
        REQUIRE(x[2] == limit && x[10] == 1 && !memcmp(mem + output, &want, sizeof(want)));
    }
};
int main() {
    puts("family,n,bytes,retired,min,median,max,loads,stores,branches,muls");
    for (auto k : {Auction, Flow, Packing}) {
        std::ifstream file("tmp/" + std::to_string(k) + ".bin", std::ios::binary);
        REQUIRE(file);
        vector<u8> code(std::istreambuf_iterator<char>(file), {});
        int n = k == Packing ? 65536 : 16384;
        vector<u32> steps(n);
        vector<array<u64, 4>> stats(256);
        auto task = [&](int col) {
            Machine m(code);
            for (int i = col * n / 256; i < (col + 1) * n / 256; i++) {
                if (k == Auction) {
                    auto a = book(i);
                    Trade t;
                    clear(a, t);
                    m.run(a, t);
                } else if (k == Flow) {
                    auto a = network(i);
                    Route r;
                    REQUIRE(route(a, r));
                    m.run(a, r);
                } else {
                    auto g = graph(i);
                    m.run(g, independent(g));
                }
                steps[i] = m.count;
                auto &v = stats[col];
                v[0] += m.loads;
                v[1] += m.stores;
                v[2] += m.branches;
                v[3] += m.muls;
            }
        };
        dispatch_apply_f(256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &task,
                         [](void *p, size_t j) { (*static_cast<decltype(task) *>(p))(j); });
        std::sort(steps.begin(), steps.end());
        printf("%s,%d,%zu,%llu,%u,%.1f,%u",
               k == Auction ? "auction"
               : k == Flow  ? "flow"
                            : "ilp",
               n, code.size(), std::accumulate(steps.begin(), steps.end(), 0ULL), steps[0],
               (steps[n / 2 - 1] + steps[n / 2]) * 0.5, steps.back());
        for (int j = 0; j < 4; j++) {
            unsigned long long t = 0;
            for (auto &v : stats)
                t += v[j];
            printf(",%llu", t);
        }
        puts("");
        fflush(stdout);
    }
}
