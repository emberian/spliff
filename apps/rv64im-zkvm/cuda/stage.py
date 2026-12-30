"""Stage the RV64IM CUDA or CPU build for Windows or Linux x86-64."""
from pathlib import Path
import argparse
import shutil
import sys
import subprocess

here = Path(__file__).resolve().parent
rv = here.parent
prover = rv.parents[1] / 'prover'
apple = prover / 'apple-metal'
ampere = prover / 'cuda-tensorcore/ampere'
lib = prover / 'libspliff/include/spliff'


def part(s, first, last):
    start = s.index(first)
    return s[start:s.index(last, start)]


def replace(s, first, last, value):
    return s.replace(part(s, first, last), value, 1)


def stage(dst, pm60=False):
    dst.mkdir(exist_ok=False)
    if pm60:
        shutil.copytree(rv/'pm60', dst/'pm60')
        shutil.copy(here/'hybrid.ps1', dst)
    else:
        subprocess.run([sys.executable, "-B", ampere/"compact36.py", dst/"compact36.hpp"], check=True)
    for name in ('blake3.c', 'blake3.h', 'blake3_impl.h', 'blake3_portable.c', 'blake3_dispatch.c',
                 'blake3_avx2_x86-64_unix.S', 'blake3_sse41_x86-64_unix.S'):
        shutil.copy(prover.parent / 'third_party/blake3' / name, dst)
    # The vendored AVX2/SSE assembly objects use the SysV ABI on both hosts.
    headers = dst/'blake3_impl.h'
    impl = headers.read_text()
    for name in ('hash_many_avx2', 'hash_many_sse41','compress_xof_sse41','compress_in_place_sse41'):
        signature = f'void blake3_{name}('
        assert impl.count(signature)==1
        impl=impl.replace(signature, '__attribute__((sysv_abi)) '+signature)
    headers.write_text(impl)
    shutil.copy(prover / 'wire_domains.h', dst)
    for src in (ampere/'cap_keys.cpp', ampere/'cap_keys.S', here/'divide.hpp', here/'driver.hpp', here/'cpu.hpp', here/'cpu_kernels.hpp', here/'cpu_rounds.hpp', here/'imma.cuh', here/'plan.hpp', here/'rings.cuh', ampere/'slot.cuh', ampere/'compact36.cuh', here/'rounds.cuh', here/'build.cmd', here/'with_lock.ps1', here/'measure.py', here/'sweep.ps1', prover.parent/'scripts/test_proof_tampering.py', here/'bench.cmd', here/'run.ps1', here/'build_linux.sh', here/'run_linux.sh', rv/'trace.inc', rv/'profile.hpp', rv/'ops.inc', rv/'replay.inc',
                ampere/'portable.hpp', ampere/'leaf.cuh', ampere/'binary_tiles.cuh'):
        shutil.copy(src, dst)
    params = dst / 'cap_keys.cpp'
    # The third split creates two more prefixes on long traces. Include
    # their public key rows in the offline directory as well.
    source = params.read_text().replace('128, 256, 257}', '128, 256, 257, 258}')
    source = source.replace('{2663, 743, 263, 503, 743, 1007, 887, 6167}',
                            '{3143, 743, 263, 503, 743, 1007, 887, 6167, 995, 6167}')
    params.write_text(source)
    # Linux links the system library, whose header declares the same helper.
    portable = (dst/'portable.hpp').read_text()
    helper = part(portable, 'static void OPENSSL_cleanse(void *p, size_t n) {\n    volatile', 'static void *alignedBuffer(size_t n) {\n    void *p')
    portable = portable.replace(helper, '#ifdef __APPLE__\n' + helper + '#else\n#include <openssl/crypto.h>\n#endif\n', 1)
    (dst/'portable.hpp').write_text(portable)
    device = (ampere / 'kernels.cu').read_text()
    device = device.split('#include "')[0] + '#include "leaf.cuh"\n'
    device += part((ampere/'native_image.cuh').read_text(), 'FN void imageMma', '// One CTA processes')
    if pm60:
        mma = device[device.index('FN void imageMma'):]
        mma += part((here/'rings.cuh').read_text(), 'FN void digits(', 'template <int rows,')
        (dst/'pm60/image_mma.cuh').write_text(mma)
    plan=(ampere/'image_plan.hpp').read_text()
    (dst/'basis.hpp').write_text(part(plan,'namespace image_plan {','inline vector<u32> expand')+'}\n')
    (dst/'kernels.cu').write_text(device + '#include "rings.cuh"\n#include "slot.cuh"\n#include "compact36.cuh"\n#include "imma.cuh"\n#include "rounds.cuh"\n#include "trace.inc"\nenum RvOp {\n#include "ops.inc"\n};\n#include "replay.inc"\n')

    # Only the host-side, scalar pieces are used. Omit unrelated NEON
    # code, Apple dispatch, sample statements and reference circuits.
    common = (lib/'common.hpp').read_text()
    common = replace(common, '#if defined(__aarch64__)', '#include <algorithm>', '#include "portable.hpp"\n')
    common = replace(common, '#include <sys/file.h>', '#include <utility>', '')
    common = replace(common, '#include "../../../../', 'namespace spliff {',
                     '#include "blake3.h"\n#include "wire_domains.h"\n')
    common = replace(common, 'inline int default_max_threads', 'struct Hash {', '''
template<class Fn> inline void par_for(int n, Fn fn) {
#pragma omp parallel for schedule(static) if(n>4)
    for (int i=0;i<n;i++) fn(i);
}
''')
    common = replace(common, 'inline void bind_blob', 'inline u64 fp61_canonical', '')
    common = common[:common.index('inline void negacyclic_mul64_i64')] + '}\n'
    if pm60:
        # Reuse the generic pair, quadratic message and tensor constructors.
        prefix = replace(common, "constexpr u64 PRIME61", "#define SPLIFF_CHECK", "")
        prefix = prefix[:prefix.index("inline u64 fp61_canonical")]
        pair = part(common, "struct PairFp3", "static_assert(sizeof(PairFp3)")
        message = part(common, "struct RoundFp3", "    // Cubic evaluation")
        message += part(common, "    bool valid() const { return at0", "static_assert(sizeof(RoundFp3)")
        tensor = part(common, "inline vector<Fp3> build_eq_fp3", "// ====")
        common = (prefix + '}\n#include "pm60/field.hpp"\nnamespace spliff {\nusing Fp3 = Extension;\n'
                  + pair + message + tensor + '}\n')
    (dst/'scalar.hpp').write_text(common)
    gaussian = (lib/'zk_gaussian.hpp').read_text().replace('#include "common.hpp"', '#include "scalar.hpp"')
    gaussian = replace(gaussian, '    int fd = open(', '    return out;', '    SPLIFF_CHECK(RAND_priv_bytes(out.data(),out.size()));\n')
    (dst/'gaussian.hpp').write_text(gaussian[:gaussian.index('struct BitWriter')]+'}\n')
    stage1 = (lib/'stage1.hpp').read_text()
    paired = (apple/'paired.hpp').read_text()
    ring = (apple/'ring.hpp').read_text()
    text = '''#pragma once
#include "gaussian.hpp"
#ifndef _WIN32
#include <openssl/evp.h>
#endif
#if defined(__GNUC__) && !defined(__clang__)
// GCC has no builtin for an eight-bit reversal.
static inline unsigned char __builtin_bitreverse8(unsigned char b) {
    b = (b & 0xF0) >> 4 | (b & 0x0F) << 4;
    b = (b & 0xCC) >> 2 | (b & 0x33) << 2;
    return (b & 0xAA) >> 1 | (b & 0x55) << 1;
}
#endif
#include <concepts>
#include <limits>
namespace spliff {
''' + part(stage1, 'template <class U> struct SharedBuf', 'inline u32 mod_pow31') + stage1[stage1.index('struct LibraMaskFp3'):]
    text += part(paired,'namespace paired {','struct Shape {') + 'constexpr bool gpu=false;\n'
    text += part(paired,'struct Transcript {','    void statement(') + part(paired,'    F challenge(', 'struct Mix {')
    text += paired[paired.index('inline void normalize('):]
    ring = replace(ring, '            CCCryptorRef aes', '            u64 ctr', '''
#ifdef _WIN32
            BCRYPT_KEY_HANDLE aes=nullptr;
            SPLIFF_CHECK(BCryptGenerateSymmetricKey(BCRYPT_AES_ECB_ALG_HANDLE,&aes,nullptr,0,
                bytes.data(),32,0)>=0);
#else
            EVP_CIPHER_CTX *aes=EVP_CIPHER_CTX_new();
            SPLIFF_CHECK(aes && EVP_EncryptInit_ex(aes,EVP_aes_256_ecb(),nullptr,bytes.data(),nullptr)==1 &&
                EVP_CIPHER_CTX_set_padding(aes,0)==1);
#endif
''')
    ring = replace(ring, '                size_t n = 0;', '                if (peak[0]', '''
                auto dst = (u64 *)(a.p + first);
#ifdef _WIN32
                ULONG written=0;
                SPLIFF_CHECK(BCryptEncrypt(aes,(PUCHAR)ctr,count*8,nullptr,nullptr,0,(PUCHAR)dst,
                    count*8,&written,0)>=0 && written==count*8);
#else
                int written=0;
                SPLIFF_CHECK(EVP_EncryptUpdate(aes,(unsigned char *)dst,&written,(const unsigned char *)ctr,
                    count*8)==1 && written==count*8);
#endif
                u64 peak[2]{};
                for(int j=0;j<count;j++)peak[0]|=(dst[j]&=P)==P;
''').replace('CCCryptorRelease(aes);','''
#ifdef _WIN32
            BCryptDestroyKey(aes);
#else
            EVP_CIPHER_CTX_free(aes);
#endif
''')
    ring = replace(ring, '    const Ring &at(int k, int j)', '    void expand(int id)', '''
    const Ring *embedded = nullptr;
    const Ring &at(int k, int j) const {
        return (embedded ? embedded : a.p)[k * n + j];
    }
''')
    if pm60:
        text = replace(text, 'struct Dot {', 'inline void normalize(', '')
        text += '#include "pm60/ring.hpp"\n'
    else:
        text += ring[ring.index('namespace paired {'):]
    (dst/'ring.hpp').write_text(text)
    common = (rv/'common.hpp').read_text()
    common = replace(common, '#ifndef CHECK_ONLY', '#include <array>', '')
    common = replace(common, '#include <sys/file.h>', 'using std::array', '')
    common = replace(common, '[[maybe_unused]] static void checkLock()', '[[maybe_unused]] static double ms()', '''
static void checkLock(){}
template<class Fn> void par(int n,Fn f){spliff::par_for(n,f);}
''')
    common = common[:common.index('using Buf = id<MTLBuffer>')] + '#define nil nullptr\n#ifdef RV_CPU_ONLY\n#include "cpu.hpp"\n#else\n#include "driver.hpp"\n#endif\n#endif\n'
    (dst/'common.hpp').write_text(common)
    blocks = (rv/'blocks.hpp').read_text()
    blocks = '#pragma once\n' + part(blocks,'constexpr int Rank', 'template <class U> static spliff::SharedBuf')
    blocks = blocks.replace('CC_SHA256(words.data(), CC_LONG(words.size() * sizeof(u32)), out.data());',
                            'CHECK(SHA256((const u8*)words.data(), words.size()*sizeof(u32),out.data()));')
    (dst/'blocks.hpp').write_text(blocks)
    kernels = (rv/'kernels.hpp').read_text()
    kernels = replace(kernels, 'static void foldCPU', '#endif\n', '''
#ifdef RV_CPU_ONLY
#include "cpu_kernels.hpp"
#else
static void fold(Shared<u32>& w,int n,const Alpha &a,Shared<i16>& z){
    Shared<u32> packed(64*24);
    std::fill_n(packed.p,packed.n,0u);
    for(int j=0;j<K;j++)for(int k=0;k<T;k++)
        packed[j/4*24+k]|=u32(u8(a[j*T+k]))<<(8*(j%4));
    int pitch=(n+1023)&-1024;
    require(n==pitch,"CUDA tensor pitch");
    Shared<i32> tmp(size_t(T)*pitch);
    Batch b;
    b.run("foldBits",pitch/1024,1,1,256,{w,packed,tmp},{u32(pitch/32)});
    b.run("narrow",n/128,1,1,128,{tmp,z},{u32(n),u32(pitch)});
    b.wait();
}
static void gram(Shared<u32>& v,int n,Shared<u32>& g){
    g.b->clear();
    Batch b;
    b.run("tensorGram",2,2,std::min(n/512,256),128,{v,g},{u32(n/32),256});
    b.wait();
    for(int i=0;i<256;i++)for(int j=0;j<i;j++)g[i*256+j]=g[j*256+i];
}
#endif
''')
    (dst/'kernels.hpp').write_text(kernels)
    for name in ('receipt', 'bus_opening', 'planes', 'cap', 'fraction', 'tables', 'layout', 'vm', 'cone',
                 'decoder', 'ports', 'field', 'private', 'device', 'outer', 'cascade', 'rounds', 'response', 'tucked'):
        s = (rv/(name+'.hpp')).read_text().replace('../../prover/apple-metal/ring.hpp','ring.hpp')
        if name=='vm':
            s=replace(s, '#include <sys/resource.h>', 'using Digest','#ifndef _WIN32\n#include <sys/resource.h>\n#endif\n')
            s=replace(s,'    rusage r{};', 'static constexpr u64 base', '''#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};
    return GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p)) ? p.PeakWorkingSetSize : 0;
#else
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return u64(r.ru_maxrss) * 1024;
#endif
}
''')
        if name=='cascade':
            s=replace(s, '        if (!file) {', '    void clear()', '        throw std::runtime_error("disk backend unavailable");\n    }\n')
        if name=='bus_opening':
            s=s.replace('dst.contents', 'dst->contents')
        if name=='fraction':
            s=s.replace('src.contents','src->contents').replace('weights.contents','weights->contents')
        if pm60 and name in ('field', 'response', 'tucked'):
            include = {'field': 'vm.hpp', 'response': 'outer.hpp', 'tucked': 'pm60/opening.hpp'}[name]
            s = f'#pragma once\n#include "{include}"\n'
        (dst/(name+'.hpp')).write_text(s)
    main = (rv/'main.mm').read_text().replace('@autoreleasepool','').replace('"metal"','"cuda"').replace('cpu|metal','cuda')
    main = main.replace('mode == "cpu" || mode == "cuda"', 'modeCPU ? mode == "cpu" : mode == "cuda" || mode == "warm"')
    main = main.replace('            run(false, mode == "cuda"', '''            if (mode == "warm") {
                int trials = argc == 7 ? std::stoi(argv[6]) : 5;
                require(trials >= 1 && trials <= 30, "warm trial count");
                for (int i=0;i<=trials;i++) {
                    maxGPU = gpuMS = 0;
                    auto suffix = "-" + std::to_string(i);
                    run(false, true, argv[2], argv[3]+suffix, argv[4]+suffix, count, "");
                }
            } else run(false, mode == "cuda"''')
    main = main.replace('usage: build/rv cuda ', 'usage: build/rv cpu|cuda|warm ')
    main = main.replace('bool compact = metal &&', 'bool compact = (metal || modeCPU) &&')
    main = '#ifdef RV_CPU_ONLY\nconstexpr bool modeCPU = true;\n#else\nconstexpr bool modeCPU = false;\n#endif\n' + main
    main = '#include "portable.hpp"\n#ifdef _WIN32\n#include "divide.hpp"\n#include <psapi.h>\n#endif\n'+main
    if pm60:
        main = main.replace('modeCPU ? mode == "cpu" : mode == "cuda" || mode == "warm"',
                            'mode == pmEngine').replace('metal ? "cuda" : "cpu"', 'pmEngine')
        main = ('#ifdef RV_PM60_IMMA\nconstexpr auto pmEngine = "hybrid";\n#else\n'
                'constexpr auto pmEngine = "cpu";\n#endif\n' + main)
        main = main.replace('usage: build/rv cpu|cuda|warm', 'usage: build/rv cpu|hybrid')
    (dst/'main.cpp').write_text(main)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('out',type=Path)
    args.add_argument('--pm60', action='store_true', help='stage the standalone CPU PM60 build')
    options = args.parse_args()
    stage(options.out, options.pm60)
