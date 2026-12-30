#pragma once
// Each R36 image is five whole pages. At the first native sumcheck the
// coefficient of x[b,k,i] is page[b,k]*row[i] - block[b]*right[k,i].
// During the 17 within-page rounds, sum over b first. No challenge is
// known yet, so preserve both products at every within-page coordinate.
namespace pages {
constexpr int size = 131072, per_image = 5;
ENTRY fold_images(const int *x, const F *page, const F *block, const F *row, const F *right, Pair *terms,
                  int blocks) {
    int i = IDX, k = i / size;
    Dot a{}, b{};
    for (int j = 0; j < blocks; ++j) {
        int v = x[j * per_image * size + i];
        a.mac(page[j * per_image + k], v);
        b.mac(block[j], v);
    }
    terms[i] = {row[i % size], a.sum()};
    terms[i + per_image * size] = {F{} - right[i], b.sum()};
}

// Before the first between-page round, recover both original factors
// at the within-page challenge. Every page keeps its own witness value.
ENTRY evaluate_pages(const int *x, const F *within, const F *page, const F *block, const Pair *terms,
                     Pair *out) {
    int j = blockIdx.x, k = j % per_image;
    Dot acc{};
    for (int i = threadIdx.x; i < size; i += 256)
        acc.mac(within[i], x[j * size + i]);
    F a = warpSum(acc.sum());
    __shared__ F partial[8];
    if (!(threadIdx.x % 32))
        partial[threadIdx.x / 32] = a;
    __syncthreads();
    if (!threadIdx.x) {
        F q = terms[k].x * page[j] + terms[k + per_image].x * block[j / per_image];
        F v{};
        for (int i = 0; i < 8; ++i)
            v = v + partial[i];
        out[j] = {q, v};
    }
}
} // namespace pages
