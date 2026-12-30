// Host-to-host measurement of one packed epoch, including both uploads.
// This is a throughput test of the two projection kernels only.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

extern "C" int osakaBin(const void *, int, const void *, void *);
extern "C" int osakaGram(const void *, int, void *);

int main() {
    using Word = uint32_t;
    constexpr int cols = 256, block = 65536, rows = 32*block, pitch = rows/32;
    std::vector<Word> w(cols*pitch), v(cols*pitch), key(cols*2*block/32), gram(cols*cols);
    std::vector<int> y(32*cols*cols);
    std::mt19937 random(99);
    for (auto data : {&w,&v,&key}) for (auto &x : *data) x = random();
    std::array<double,5> elapsed{};
    for (int run = -1; run < int(elapsed.size()); ++run) {
        auto start = std::chrono::steady_clock::now();
        if (osakaBin(w.data(),32*cols,key.data(),y.data()) ||
            osakaGram(v.data(),rows,gram.data())) return 1;
        auto end = std::chrono::steady_clock::now();
        if (run >= 0) elapsed[run] = std::chrono::duration<double,std::milli>(end-start).count();
        for (int c = 0; c < cols; ++c) {
            int r = (19*c+7)%cols;
            Word expected = 0;
            for (int i = 0; i < pitch; ++i)
                expected += std::popcount(v[c*pitch+i]&v[r*pitch+i]);
            if (gram[c*cols+r] != expected) return 2;
            int col = 32*c+(c%32), sum = 0;
            for (int i = 0; i < block/32; ++i) {
                Word x = w[col*(block/32)+i];
                int j = 2*r*(block/32)+i;
                sum += std::popcount(x&key[j])-std::popcount(x&key[j+block/32]);
            }
            if (y[col*cols+r] != sum) return 3;
        }
    }
    std::sort(elapsed.begin(),elapsed.end());
    std::printf("Bin1 + Gram rows=%d samples=5 min_ms=%.3f median_ms=%.3f max_ms=%.3f\n",
                rows,elapsed.front(),elapsed[2],elapsed.back());
}
