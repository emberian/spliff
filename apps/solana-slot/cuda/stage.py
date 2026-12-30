"""Stage a Win64 build from the same v7 prover sources as the Apple build."""
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
slot = here.parent
root = slot.parents[1]
lib = root / 'prover/libspliff/include/spliff'
paired = root / 'prover/apple-metal'
amp = root / 'prover/cuda-tensorcore/ampere'
rv = root / 'apps/rv64im-zkvm/cuda'


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'expected a unique {old!r}')
    return s.replace(old, new)


def cut(s, start, end, new=''):
    i = s.index(start)
    return s[:i] + new + s[s.index(end, i):]


def stage(dst):
    dst.mkdir(exist_ok=False)
    for name in ['spliff', 'cones', 'tmp']:
        (dst/name).mkdir()
    for f in [*here.glob('*.hpp'), *here.glob('*.cuh'), *here.glob('*.cpp'),
              here/'build.cmd', here/'run.cmd', rv/'divide.hpp', amp/'portable.hpp', amp/'leaf.cuh',
              amp/'shared_b4.cuh', amp/'binary_tiles.cuh', rv/'rounds.cuh', amp/'slot.cuh',
              root/'prover/wire_domains.h', slot/'build/cdt.inc']:
        shutil.copy(f, dst)
    shutil.copy(slot/'build/tmp/cdt.inc', dst/'tmp')
    for f in (slot/'cones').glob('*.cone'):
        shutil.copy(f, dst/'cones')
    for name in ('blake3.c', 'blake3.h', 'blake3_dispatch.c', 'blake3_impl.h',
                 'blake3_portable.c', 'blake3_avx2_x86-64_unix.S', 'blake3_sse41_x86-64_unix.S'):
        shutil.copy(root/'third_party/blake3'/name, dst)
    f = dst/'blake3_impl.h'
    s = f.read_text()
    for symbol in ('hash_many_avx2', 'hash_many_sse41', 'compress_xof_sse41', 'compress_in_place_sse41'):
        sig = 'void blake3_' + symbol + '('
        s = replace(s, sig, '__attribute__((sysv_abi)) ' + sig)
    f.write_text(s)

    # Reuse the CUDA finite field, 64-point transforms, fold and BMMA tiles.
    s = (amp/'kernels.cu').read_text().split('#include "')[0]
    # The outer projection sums independently rotated 64K strips with
    # the same BMMA tile, reading the original long column stride.
    f = dst/'binary_tiles.cuh'
    tile = replace(f.read_text(), 'template <bool Gram>', 'template <bool Gram, bool Sum = false>')
    tile = replace(tile, 'int pitch, int n) {\n    int row', 'int pitch, int n, int strideA=0) {\n    int row')
    tile = replace(tile, 'a + row * pitch, pitch, start', 'a + row * (Sum?strideA:pitch), Sum?strideA:pitch, start')
    tile = replace(tile, 'int first = blockIdx.z * 16, stride = gridDim.z * 16;',
                   'int first = Sum ? 0 : blockIdx.z*16, stride = Sum ? 16 : gridDim.z*16;')
    tile = replace(tile, '            } else\n                reinterpret_cast<int *>(out)',
                   '            } else if (Sum) atomicAdd(out+r*256+c/2,W(s[0]-s[1]));\n            else reinterpret_cast<int *>(out)')
    tile = replace(tile, 'out)[r * 256 + c / 2]', 'out)[r * n + c / 2]')
    f.write_text(tile)
    rings = (rv/'rings.cuh').read_text().split('FN void digits(')[0]
    (dst/'kernels.cu').write_text(s + '#include "leaf.cuh"\n' + rings +
                                  '#include "rounds.cuh"\n#include "slot_gpu.cuh"\n')

    cap = (amp/'compact36.cuh').read_text()
    # The slot cap always uploads a contiguous key. Keep the launch
    # signature stable with either version of the shared pitched kernel.
    for name, args in [('capMac', 'int n, int rank, int chunks'), ('capProject', 'int n, int rank')]:
        start = cap.index('ENTRY ' + name + '(')
        end = cap.index('\n}', start)
        kernel = cap[start:end]
        if args + ', int pitch)' in kernel:
            kernel = replace(kernel, args + ', int pitch)', args + ')')
            kernel = replace(kernel, 'k * pitch', 'k * n')
        cap = cap[:start] + kernel + cap[end:]
    # v7 absorbs both endpoints. Accumulate the second explicitly, keeping
    # the same independent endpoint check in K0RoundDriver::send.
    cap = replace(cap, 'Acc x{}, y{}, a{}, b{};', 'Acc x{}, y{}, a{}, b{}, x1{}, y1{};')
    cap = replace(cap, 'mac(x, y, p + i, q + i, k);',
                  'mac(x, y, p + i, q + i, k); mac(x1,y1,p+i+8,q+i+8,k);')
    cap = replace(cap, 'U at = groupSum(join(x, y), sm), lead',
                  'U at = groupSum(join(x, y), sm), at1 = groupSum(join(x1,y1), sm), lead')
    cap = replace(cap, 'out[blockIdx.x * 16 + k] = at;', 'out[blockIdx.x*24+k]=at; out[blockIdx.x*24+8+k]=at1;')
    cap = replace(cap, 'out[blockIdx.x * 16 + 8 + k] = lead;', 'out[blockIdx.x*24+16+k]=lead;')
    (dst/'compact36.cuh').write_text(cap)

    # Only the scalar/key generation part of Stage 1 is needed on the CPU.
    out = dst/'spliff'
    s = (lib/'common.hpp').read_text()
    s = cut(s, '#include <arm_neon.h>', '#include <algorithm>', '#include "platform.hpp"\n')
    s = cut(s, '#include <sys/file.h>', '#include <utility>')
    s = cut(s, '#include "../../../../', 'namespace spliff {',
            '#include "blake3.h"\n#include "wire_domains.h"\n')
    s = cut(s, 'inline int g_max_threads', 'struct Hash {', '''
inline constexpr int g_max_threads = 8;
template<class Fn> inline void par_for(int n, Fn fn) {
#pragma omp parallel for schedule(static) if(n>4)
    for (int i=0; i<n; ++i) fn(i);
}
''')
    s = cut(s, 'alignas(64) inline constexpr float BIT_NIBBLE', '} // namespace spliff')
    # ARM AESE adds key i before SubBytes. On x86, XOR key 0
    # first and let each AESENC add the following round key.
    s = replace(s, 'array<uint8x16_t, 11> rk;', 'u8 rk[176];')
    s = cut(s, '        u8 raw[176];', '    inline void blocks4', """
        h.get(rk, sizeof(rk), 0);
    }
""")
    s = cut(s, '        u64 p0[2] = {ctr + 0, dom}', '\n    }\n};',
            '        aes_blocks4(rk, ctr, dom, b0, b1, b2, b3);')
    (out/'common.hpp').write_text(s)
    s = (lib/'stage1.hpp').read_text()
    s = cut(s, '    // Async Metal 4', 'struct SharedBlockBin1 {', '};\n')
    s = cut(s, '    // Bit-exact Apple AMX', 'struct Int8Folder {', '};\n')
    s = cut(s, '#ifdef SPLIFF_ENABLE_METAL\n    id<MTLCommandBuffer> fold_bits_async', 'struct LibraMaskFp3', '};\n')
    (out/'stage1.hpp').write_text(s)
    s = (lib/'zk_gaussian.hpp').read_text()
    s = cut(s, '    int fd = open(', '    return out;', '    arc4random_buf(out.data(),out.size());\n')
    (out/'zk_gaussian.hpp').write_text(s)
    for name in ['cone','outer_pcs','protocol','scratch_table','cascade_tie','libspliff']:
        s = (lib/(name+'.hpp')).read_text()
        if name == 'outer_pcs':
            s = replace(s, 'struct StreamMatrix36 {', '#include "cap.hpp"\nstruct StreamMatrix36 {')
            s = cut(s, '        size_t size = size_t(m_cols) * kb * 64;', '    vector<array<K0_36, 8>> slot_functional_base', """
        vector<i64> v(size_t(m_cols)*r_col*64);
        for(int c=0;c<m_cols;c++) for(int r=0;r<r_col;r++) {
            i8 b[64];
            if constexpr (std::is_invocable_v<RingFn,int,int,i8 *>) ring(c,r,b);
            else std::copy_n(ring(c,r),64,b);
            std::copy_n(b,64,v.data()+(size_t(c)*r_col+r)*64);
        }
        cap_image(*this,m_cols,r_col,kb,v,t_out);
    }

    template<class T>
    void commit_cols_fast_slots(const T &w,size_t len,int cols,int rings,int kb,vector<u64>& out,
                                size_t off=0,bool=false) const {
        vector<i64> v(size_t(cols)*rings*64);
        for(size_t i=0;i<std::min(v.size(),len);i++) v[i]=w[off+i];
        cap_image(*this,cols,rings,kb,v,out);
    }
""")
        if name == 'protocol':
            s = cut(s, 'inline void k0_table_rounds(', 'inline void fold_k0_slot_sumcheck(',
                    '#include "cap_rounds.hpp"\n')
            s = cut(s, '    FoldedPublicStatement(const', 'struct KroneckerAdjointWeights', '};\n')
        if name == 'libspliff':
            s = replace(s, '        SPLIFF_CHECK(attempt < 256);',
                        '        SPLIFF_CHECK(attempt < 256);\n        slot_attempts = attempt + 1;')
        (out/(name+'.hpp')).write_text(s)

    for name in ['paired','statement','ring','adjoint','contract','opening','split']:
        s = (paired/(name+'.hpp')).read_text()
        s = s.replace('../libspliff/include/spliff/', 'spliff/')
        if name == 'ring':
            s = replace(s, 'Matrix(projections, n, gpu)', 'Matrix(projections, n, false)')
            s = replace(s, '#include "engines_paired.hpp"', '#include "paired.hpp"\n#include "driver.hpp"')
            s = replace(s, 'namespace paired {', 'namespace paired {\nconstexpr bool gpu=true;')
            s = cut(s, '            CCCryptorRef aes', '            u64 ctr', '''
            BCRYPT_KEY_HANDLE aes = nullptr;
            SPLIFF_CHECK(BCryptGenerateSymmetricKey(BCRYPT_AES_ECB_ALG_HANDLE, &aes,
                nullptr, 0, bytes.data(), 32, 0) >= 0);
''')
            s = cut(s, '                size_t n = 0;', '                if (peak[0]', '''
                auto dst = (u64 *)(a.p + first);
                ULONG written = 0;
                SPLIFF_CHECK(BCryptEncrypt(aes,(PUCHAR)ctr,count*8,nullptr,nullptr,0,
                    (PUCHAR)dst,count*8,&written,0)>=0 && written==count*8);
                u64 peak[2]{};
                for(int j=0;j<count;j++) peak[0]|=(dst[j]&=P)==P;
''')
            s = replace(s, 'CCCryptorRelease(aes);', 'BCryptDestroyKey(aes);')
            s = replace(s, '            Ring single[8];', '            lut[b*256]={};\n            Ring single[8];')
            s = cut(s, '// A dispatch computes NTT', 'inline void randomDigits', '#include "matrix.hpp"\n')
        if name == 'opening':
            # The first CUDA sumcheck stores the image-prefix coefficients
            # as two factored rows. All other sections use absolute offsets.
            s = replace(s, '    Weights q;','''    ImageTerms images;
    Weights q;
    F *dense(int off) {
        require(off >= images.skip && size_t(off - images.skip) < q.size(), "dense coefficient offset");
        return q.data() + (off - images.skip);
    }''')
            s = replace(s, 'Point *p = nullptr)\n        : point(p), q(p ? 0 : n)',
                        'Point *p = nullptr, int skip = 0, int rows = 0)\n        : point(p), images(n, skip, rows), q(p ? 0 : n - skip - rows)')
            s = replace(s, 'int k = s.ix(j);', 'int k = s.ix(j) - images.skip; SPLIFF_CHECK(k >= 0 && size_t(k + (s.d - 1) * D) < q.size());')
        if name == 'split':
            s = cut(s, 'inline F linearRounds', '// q is the public', '#include "rounds.hpp"\n#endif\n')
            s = s.split('using Equations =')[0] + 'using Equations = std::function<void(System &)>;\n}\n'
        (dst/(name+'.hpp')).write_text(s.replace('SPLIFF_ENABLE_METAL', 'SLOT_CUDA'))

    # The slot protocol selects the writer at compile time. Keep the verifier,
    # shape, hash order, all binding equations, rejection test and codec shared.
    for name in ['slot_layout','slot_cascade','slot_outer','slot_linear','packed_commit','tucked',
                 'bridge','bridge_row','shred','shred_row','poh','poh_row','muldiv','muldiv_row',
                 'edwards_rows','edwards_adjoint','memory_rows','memory_adjoint','execution_rows',
                 'execution_adjoint','block36','lookup','product_sum','byte_pair','layer']:
        s = (slot/(name+'.hpp')).read_text().replace('../../prover/apple-metal/', '')
        s = s.replace('SPLIFF_ENABLE_METAL','SLOT_CUDA').replace('@autoreleasepool','')
        if name == 'tucked':
            s = replace(s, 'eq.q[start + D * i + j]', '*eq.dense(start + D * i + j)')
        if name == 'layer':
            s = replace(s, '        par_for(count, [&](int i) {', '''        if (s.images.skip && !input.off) {
            s.images.row = row;
            s.images.page_scale = b;
        }
        par_for(count, [&](int i) {
            if (input.off + i * page < s.images.skip) {
                for (int j = 0; j < rank * D; ++j)
                    s.add(images, i * rank * D + j, F{} - b[i] * y[j]);
                return;
            }''')
            s = replace(s, 's.q.data() + input.off + i * page', 's.dense(input.off + i * page)')
        if name == 'block36':
            s = cut(s, '            par_for(blocks, [&](int b) {', '        for (int i = 0; i < blocks * rank * D; ++i) {\n            int j = (i / D % rank)', '''
            s.images.blocks(row, weights);
            require(images.off == 0 && images.len() == s.images.skip, "image prefix");
            s.images.right = std::move(right);
            s.images.block_scale = weights;
        }
''')
            # Store the same Shoup quotients in input-major order for
            # coalesced loads across 64 frequencies and all 20 ranks.
            s = replace(s, '(h * rank * width + i) * D + j',
                        '((h * width + i % width) * rank + i / width) * D + j')
            s = cut(s, '        // Both NTT primes', '    // Independent coefficient-space',
                    '        image36(key, w, n, blocks, x.p + images.off);\n    }\n')
        if name == 'packed_commit':
            s = cut(s, 'inline void packed_commit', 'inline void evaluate_bits')
            s = cut(s, '    int n = row.size()', '} // namespace slot', '''
    digits(x, dest.off, bit_matrix(row, tile, offset));
}
''')
        if name == 'slot_cascade':
            s = cut(s, '    if (round == 0) {', '#endif\n    auto residual',
                    '    reset_digits(x, c, z, next);\n')
        (dst/(name+'.hpp')).write_text(s)
    s = (slot/'mul384.hpp').read_text()
    (dst/'mul384.hpp').write_text(s[s.index('namespace radix384'):s.index('inline Coeff polynomial')]+'}\n')


if __name__ == '__main__':
    stage(Path(sys.argv[1]))
