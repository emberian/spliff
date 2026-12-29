// All prefix images and their blind-only suffixes enter the same form.
// Keep the signed wire digits intact. The two final groups are byte planes.
constexpr i64 MaxMass = 80000000;
static_assert(MaxMass * 63 + MaxAux * 128 + 63 < i64(Q36 / 2));
static_assert(2 * (MaxMass + 1) + 1 < Top * 43);
struct Prefix {
    int id, start, len, bound, offset;
    Image root;
};
struct Bridge {
    int digits, rings;
    const vector<Prefix> &prefixes;
    const u64 *target;
    vector<const u64 *> weights;
    Digits witness;
    Bridge(const Wire &io, const Digits &data, const vector<Prefix> &list,
           const u64 *w, const u64 *v, int size)
        : digits(list.back().start + list.back().len), rings(digits / 64 + Aux + Pad),
          prefixes(list), target(v), weights(digits / 64) {
        i64 mass = 0;
        for (const auto &p : list) {
            int n = p.len - Blind * 64;
            require(n > 0 && p.offset + n <= size);
            mass += i64(n) * p.bound;
            for (int j = 0; j < n; j += 64)
                weights[(p.start + j) / 64] = w + 3 * (p.offset + j);
        }
        // Each weight is < P. The quotient is bounded by mass+1 and
        // each subsequent carry by 2*(mass+1)+1, including both signs.
        require(mass <= MaxMass);
        if (!io.prove)
            return;
        require(int(data.size()) == digits);
        const i64 *x = data.data();
