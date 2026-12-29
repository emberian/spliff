// Build with the compact target's flags and include path. Expose the
// selected constants and boundary predicates without reading a proof.
#include "zen.hpp"
#include "bridge.hpp"

static void emit(const char *key, u128 n) {
    char digits[40]{};
    auto p = digits + sizeof(digits) - 1;
    do {
        *--p = '0' + n % 10;
        n /= 10;
    } while (n);
    printf("%s %s\n", key, p);
}

// Read public prefix shapes as (data rings, coefficient bound) pairs.
// Apply exactly the same schedule and norm propagation as the two readers.
static void opening() {
    using namespace compact36;
    int count;
    while (scanf("%d", &count) == 1) {
        vector<u64> limits;
        for (int j = 0; j < count; ++j) {
            int rings, bound;
            CHECK(scanf("%d%d", &rings, &bound) == 2 && rings > 0 && rings + Blind <= 2048);
            CHECK(bound == 128 || bound == 512);
            limits.insert(limits.end(), rings, u64(64) * bound * bound);
            limits.insert(limits.end(), Blind, Small2);
        }
        limits.insert(limits.end(), Aux, Small2);
        limits.insert(limits.end(), Pad, Digit2);
        for (int i = 0; i < steps; i++) {
            Hop hop(Layout(i, limits.size(), cols[i], ranks[i], planes[i]));
            limits = hop.bound(std::move(limits));
            CHECK(hop.shift <= UINT64_MAX);
            if (hop.leaf) {
                // Exercise both signs of the coordinate ceiling using
                // the same predicate as the standalone verifier.
                Digits z(hop.n * 64);
                const u128 squared = 196 * u128(hop.var);
                u64 r = root_up(squared);
                if (u128(r) * r > squared)
                    --r;
                for (int sign : {-1, 1}) {
                    z.front() = sign * i64(r);
                    CHECK(hop.bounded(z));
                    z.front() += sign;
                    CHECK(!hop.bounded(z));
                }
            }
            printf("hop %d %d %d %d %d %d %d %d %d %llu %llu %llu %d %d\n", hop.m, hop.rank, hop.dz,
                   hop.h, hop.vars, hop.maskrings, hop.n, hop.cm, hop.ev,
                   (unsigned long long)row_op(hop.m), (unsigned long long)hop.shift,
                   (unsigned long long)hop.var, hop.threes, hop.twos);
        }
    }
}

int main(int argc, char **) {
    if (argc == 2) {
        opening();
        return 0;
    }
    using namespace pcs;
    emit("K", K);
    emit("T", T);
    emit("H", H);
    emit("R", R);
    emit("block_degree", L);
    emit("block_rank", Rank);
    emit("block_width", Row);
    emit("p1", P[0]);
    emit("p2", P[1]);
    emit("projection_sq", B_proj_sq);
    emit("zmax", Zmax);
    emit("q", Q36);
    emit("omega", omega);
    emit("D", D);
    emit("rank", pcs::rank);
    emit("width", width);
    emit("slots", slots);
    emit("degree", degree);
    emit("pad", pad);
    emit("terms", terms);
    emit("blind", blind);
    emit("m_eq", equationRings);
    emit("m_mlwe", freeRings);
    emit("response", responseN);
    emit("base_sigma", Sigma);
    emit("scale", sampleScale);
    emit("variance", variance);
    emit("shift_sq", shiftLimit);
    emit("at_limit", allowedShift(variance / 144));
    emit("over_limit", allowedShift(variance / 144 + 1));
    emit("negative", allowedShift(-1));
    emit("coord_sq", coordinateLimit2);
    emit("norm_sq", responseLimit2);
    emit("limit", Tape::limit);
    emit("leaf_rank", compact36::LeafRank);
    emit("leaf_blind", compact36::LeafBlind);
    emit("prefix_rank", compact36::Root);
    emit("prefix_blind", compact36::Blind);
    emit("wide", compact36::Wide);
    emit("den", compact36::WideDen);
    emit("aux", compact36::Aux);
    emit("lift_pad", compact36::Pad);
    emit("max_mass", compact36::MaxMass);
    emit("top", compact36::Top);
    emit("max_aux", compact36::MaxAux);
    emit("small", compact36::Small);
    emit("base", compact36::Base);
    emit("reps", compact36::Reps);
    emit("steps", compact36::steps);
    emit("rice_max_k", compact36::GOLOMB_RICE_MAX_K);
    emit("rice_max_q", compact36::GOLOMB_RICE_MAX_Q);
    emit("image_bits", imageBits(last));
    emit("bank_size", Cascade::bankSize);
    emit("bank_fields", Cascade::compactBank({}).size());
    emit("limbs", limbs);
    emit("radix", radix);
    for (int i = 0; i <= last; i++)
        printf("layer %d %d %d %d %d %d %d\n", height[i], stride(i), imageWidth(i), imageDigits(i),
               digits(i), planes(i), liftDigits(i));
    for (Kind kind : {SHA16, SHA64, SIMON, BLAKE}) {
        Shape s(kind);
        printf("work %s %d %d\n", s.name(), s.m, s.blocks());
    }
}
