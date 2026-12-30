// Standalone checks for the CPU reference arithmetic, independent of
// the prover and of the extension-field polynomial implementation.
#include "../portable.hpp"
#include "../outer.hpp"
#include <iostream>
namespace paired {
static Poly multiply(const Poly &x, const Poly &y) {
    Poly z{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            i128 a = i128(x[i]) * y[j] % P;
            auto &b = z[(i + j) % D];
            b = (P + i128(b) + (i+j < D ? a : -a)) % P;
        }
    return z;
}
static void test() {
    static_assert(sizeof(F) == 8 * sizeof(u64) && slotCount == 8 && blockRank == 20);
    SampleFp3 rng(Hash("rv64/pm60/regression/v1"));
    for (int t = 0; t < 32; ++t) {
        Poly x, y, adj;
        for (auto &v : x) v = t ? rng.limb() : P-1;
        for (auto &v : y) v = t ? rng.limb() : P-1;
        adj[0] = x[0];
        for (int i = 1; i < D; ++i) adj[i] = (P - x[D-i]) % P;
        auto a = fft(x), b = fft(y);
        require(ifft(a) == x && ifft(adjointRing(a)) == adj, "PM60 transforms");
        Ring product{};
        mac(product, a, b);
        require(ifft(product) == multiply(x,y), "PM60 negacyclic product");
        require(product[0] == a[0] * b[0], "PM60 slot multiplication");
        auto v = rng.field();
        require(v * v.inverse() == F::one(), "PM60 inverse");

        Weights r(6), w(D);
        for (auto &f : r) f = rng.field();
        for (auto &f : w) f = rng.field();
        Point p(r);
        F expected{};
        for (int k = 0; k < D; ++k) {
            F value{};
            for (int j = 0; j < D; ++j) {
                auto z = p.lo[(k-j+D)%D].times(x[j]);
                value = j > k ? value - z : value + z;
            }
            expected = expected + value * w[k];
        }
        require(Point::dot(a, p.dual(spectra(w.data()))) == expected, "PM60 public transpose");
    }
}
}
int main() {
    paired::test();
    std::cout << "PASS PM60 field, ring, adjoint and public transpose\n";
}
