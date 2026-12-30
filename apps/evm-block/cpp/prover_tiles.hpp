#pragma once
#include "zk_spliff_pcs.hpp"
#include <functional>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#ifdef PROVER
namespace zkevm {

// A resident tile is the actual kernel input, including the shorter pitch
// of the last epoch. With a small cache, rebuild one epoch per visit from
// the compact hint rows. Neither path writes witness bits to the filesystem.
struct PackedEpochs {
    using Buffer = spliff::SharedBuf<u32>;
    static constexpr int words = H_BLK/32;
    static constexpr int width = GramEpoch::BLOCKS;
    int blocks = 0;
    mutable vector<Buffer> tiles;
    std::function<void(int,int,u32 *)> rebuild;

    void allocate(int count, bool metal) {
        blocks = count;
        tiles.resize((blocks+width-1)/width);
        for (int b = 0; b < blocks; b += width)
            tiles[b/width].alloc(size_t(std::min(width,blocks-b))*K_COLS*words,metal);
    }

    template<class Fn>
    void visit(Fn fn, bool metal = false) const {
        Buffer tmp;
        for (int b = 0; b < blocks; b += width) {
            int n = std::min(width,blocks-b);
            if (!rebuild) {
                fn(b,n,tiles[b/width]);
                continue;
            }
            size_t count = size_t(n)*K_COLS*words;
            if (tmp.n != count) tmp.alloc(count,metal);
            std::fill_n(tmp.p,count,0u);
            rebuild(b,n,tmp.p);
            fn(b,n,tmp);
        }
    }
};

// Only complete tables and complete block images are cached. Reserve space
// for replay, compact hints, sumcheck vectors and the outer commitment.
inline size_t proverCacheBytes() {
    constexpr size_t MiB = 1ull<<20;
    if (const char *s = std::getenv("OSAKA_CACHE_MIB")) {
        char *end = nullptr;
        auto n = std::strtoull(s,&end,10);
        require(*s >= '0' && *s <= '9' && !*end && n <= SIZE_MAX/MiB,"invalid OSAKA_CACHE_MIB");
        return n*MiB;
    }
    size_t available = 0;
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) available = mem.ullAvailPhys;
#elif defined(__APPLE__)
    u64 physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize",&physical,&len,nullptr,0)==0) available = physical/2;
#else
    std::ifstream info("/proc/meminfo");
    string name;
    while (info >> name) {
        if (name == "MemAvailable:") {
            size_t kb;
            if (info >> kb) available = kb*1024;
            break;
        }
        std::getline(info,name);
    }
#endif
    return std::min<size_t>(48ull<<30,available*2/3);
}

} // namespace zkevm
#endif
