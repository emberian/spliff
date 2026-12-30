"""Generate the shared p61 prefix opening once for both slot backends."""
from pathlib import Path
import runpy
import sys

amp = Path(__file__).resolve().parents[2] / "prover/cuda-tensorcore/ampere"
path = Path(sys.argv[1])
module = runpy.run_path(str(amp / "compact36.py"))
module["stage"](path)
change = module["change"]
src = path.read_text()
# Keep SLDGR v10 deterministic with either generation of the shared adapter.
if 'spliff/r36/p61-prefix/v2' in src:
    src = change(src, 'spliff/r36/p61-prefix/v2', 'spliff/r36/p61-prefix/v3')
    src = change(src, 'cols[] = {32, 12, 6, 4, 3}', 'cols[] = {32, 12, 8, 6, 3}')
if 'spliff/r36/p61-prefix/v3' not in src or 'cols[] = {32, 12, 8, 6, 3}' not in src:
    raise ValueError("unsupported slot R36 parameters")
# The short reset is already in balanced digits. Give that prefix an
# explicit plane count of one. Its byte bound, lift and norm are identical.
src = change(src, "list.size() < 64 && (planes == 2 || planes == 3)",
             "list.size() < 64 && (planes == 1 || planes == 2 || planes == 3)")
# Reject a nonunit challenge in any of the eight factors. Both sides
# use the shared sampler unchanged, without an extra redraw.
src = change(src, "        if (below(total, row))\n            return a;", """        if (below(total, row)) {
            for (const auto &column : a) {
                u64 v[64];
                for (int j = 0; j < 64; ++j)
                    v[j] = q36_from_signed(column[j]);
                for (const auto &slot : ring36().poly_to_slots_k0(v))
                    require(!(slot == K{}));
            }
            return a;
        }""")
# The shared API has a CUDA backend and a scalar fallback. Dispatch the
# same two integer products to Metal without changing the wire driver.
src = change(src, '// Stream matrix rows directly', '''#ifdef SPLIFF_ENABLE_METAL
#include "cap_metal.hpp"
#endif
// Stream matrix rows directly''')
src = change(src, '    const Key matrix(id, h, cache_pages ? rank : 0);', '''    const Key matrix(id, h, cache_pages ? rank : 0);
#ifdef SPLIFF_ENABLE_METAL
    if (cache_pages && m * h >= 128) {
        Image out;
        if (metal_commit(matrix, x, m, h, rank, out))
            return out;
    }
#endif''')
src = change(src, '\n    Digits z(n * 64);', '''\n#ifdef SPLIFF_ENABLE_METAL
    return metal_fold(w, n, a);
#endif
    Digits z(n * 64);''')
path.write_text(src)
