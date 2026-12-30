// Public fold schedule. Only the last three images and their evaluations
// are sent directly. Earlier images are digits of the next opening.
constexpr int cols[] = {16, 8, 6, 5, 3};
constexpr int ranks[] = {5, 5, 5, 5, LeafRank};
constexpr int planes[] = {3, 2, 2, 2, 0};
constexpr int steps = std::size(cols);
static_assert(std::size(ranks) == steps && std::size(planes) == steps);
static_assert(LeafRank == pcs::rank && LeafBlind >= pcs::equationRings + pcs::freeRings);
static_assert(Blind >= Root + pcs::freeRings && Q36 == pcs::Q36 && P == prime);
static_assert(Wide == 12 && WideDen == 1);
