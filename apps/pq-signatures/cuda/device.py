"""Adapt the Ampere arena and kernel dispatch without changing its integer maps."""
def adapt(out, edit, section):
    p = out/"kernels.cu"
    p.write_text(p.read_text() + '\n#include "signature.cuh"\n#include "tiles.cuh"\n')
    p = out/"trace.cuh"
    s = p.read_text()
    s = edit(s, "int i = (IDX / 32 * gates + idx++) * 32 + threadIdx.x % 32;",
             "int i = (IDX / (K/32) * gates + idx++) * (K/32) + IDX % (K/32);")
    p.write_text(s)
    p = out/"gpu_cuda.hpp"
    s = p.read_text()
    s = edit(s, "    Shape shape;", """    Shape shape;
    Buffer accum;
#include "scheduling.inc"
#include "stream.inc"
""")
    s = edit(s, "    Gpu(const Dag &s,", "    Gpu(const pq::Program &program, const Statement &s,")
    s = edit(s, "        static_assert(D == 64", """        layout = program.l;
        static_assert(CW == 4096);
        static_assert(D == 64""")
    if "if (s.work.stem)" in s:
        s = section(s, "        if (s.work.stem)", "        driver(cuStreamCreate(&transfer", "")
    s = section(s, "        size_t packed = size_t(K)", "        layer[last].alloc", '#include "memory.inc"\n')
    s = edit(s, "        leaves = std::max(leaves, size_t(1) << terms);", "")
    s = edit(s, "len % h) * 4, (h - len % h)", "len % h) * 4ull, (h - len % h)")
    s = section(s, "        // The large buffer", "        partial.alloc", """
        schedule(program);
        accum.alloc(*this, (1<<20)*sizeof(Round));
""")
    s = section(s, "        OPENSSL_cleanse(planes,", "        OPENSSL_cleanse(messages,", "")
    s = edit(s, "        y.alloc(*this, R * K * blocks * 4);", "")
    s = edit(s, "        imagesBuf.alloc(*this, std::max({maxCols * sizeof(pcs::Eval),",
             "        imagesBuf.alloc(*this, std::max({layer[1].bytes / (4*H) * sizeof(pcs::Eval),")
    s = edit(s, "        values.alloc(*this, 80 << 20);", "        values.alloc(*this, 96 << 20);")
    s = edit(s, "    static constexpr size_t capacity = 16 << 20;",
             "    static constexpr size_t capacity = 64 << 20;")
    s = section(s, "    // Optional KAT diagnostic", "    void project(", "")
    s = edit(s, '        if (!cone) {', '        if (cone) {')
    s = edit(s, '            run("foldBits", pitch / 1024,', '''            int pitch = cone ? layout.cone : layout.pitch;
            run("foldBits", pitch / 1024,''')
    s = edit(s, "vf.p, params.p, a.p, shape.m, pitch", "vf.p, params.p, a.p, layout.cone, layout.cone")
    s = edit(s, "    void qImages(int step, int off, int n)", "    void qImages(int step, CUdeviceptr x, int n)")
    s = edit(s, "        auto x = layer[step].at(size_t(off) * 4, size_t(len) * 4);", "")
    s = edit(s, "qImages(last, off * responseN, n)", "qImages(last, layer[last].p + 4ull * off * responseN, n)")
    s = section(s, "    void images(int step,", "    vector<i64> qSum", "")
    s = section(s, "    void auxiliary(int dst,", "    void sideWeights", "")
    s = edit(s, 'fixed = 3 * K + blocks + R + 2', 'fixed = 4 * K + blocks + 2 * R + 2')
    s = section(s, "        b.clear(dst * sizeof(F)", "        params.put(weights.data(), fixed", """
        b.p = arena.p + layer[1].bytes;
        b.bytes = arena.bytes - layer[1].bytes;
        b.clear(0, pcs::ceildiv(len,H)*H*sizeof(F));
        auto q = b.p;
""")
    s = edit(s, "(dst + ny + 2 * ng) * sizeof(F)", "(ny + 2 * ng) * sizeof(F)")
    s = edit(s, '            run("checkSide", 256, 128, layer[1].at(dst * 4,',
             '''            run("linksPQ", K*2, 128, q, params.p+(fixed-K-R)*sizeof(F), blocks, K/layout.segments);
            run("checkSide", 256, 128, layer[1].at(dst * 4ull,''')
    s = edit(s, '        poly.upload(c);', '        expandImages();\n        poly.upload(c);')
    s = edit(s, "        CHECK(size_t(padded) * cols * sizeof(F) <= b.bytes);", """
        int skip = step == 1 ? K*blocks*CW/h : 0;
        if (step > 1) {
            size_t work = std::max(size_t(256)<<20, size_t(cols)*h*sizeof(Pair)/8);
            setViews(0,work,work,arena.bytes-work);
        }
        CHECK(size_t(padded)*(cols-skip)*sizeof(F) <= b.bytes);""")
    s = edit(s, "b.clear(first * h * sizeof(F)", "b.clear((first-skip) * h * sizeof(F)")
    s = edit(s, "b.upload(reset, prev.z * h * sizeof(F)", "b.upload(reset, (prev.z-skip) * h * sizeof(F)")
    s = edit(s, "return b.at(offset * h * sizeof(F)", "return b.at((offset-skip) * h * sizeof(F)")
    s = edit(s, '                    run("adjointB4", {count / 16, size / 8}, 256, poly.p, values.p, q(off), size);', '')
    s = edit(s, "        int digits = std::exchange(digitLayer, 0);", """
        int digits = std::exchange(digitLayer, 0);
        if (digits == 1) {
            earlyRounds(len,count,consume);
            digits = 0;
        }""")
    s = edit(s, "        while (count > 0 && len > 256)", "        while (count > 0)")
    s = section(s, "        // Once the whole remaining table", "        return end;", "")
    s = edit(s, "if (!getenv(\"SPLIFF_CPU_CAP\"))", "")
    p.write_text(s)
    p = out/"build.cmd"
    s = p.read_text()
    s = s[:s.index('if "%1"=="gpu"')] + '\n'.join(line for line in s.splitlines() if line.startswith("clang -O3")) + """
set "host=-DCUDA_PROVER -I"%CUDA%\\include" driver.cpp %objs% -lpsapi -L"%CUDA%\\lib\\x64" -lcuda"
for %%k in (1024 512) do (
    if "%1"=="control" (
        clang++ %flags% -DARITY=%%k -DPQ_NEGATIVE_CONTROL %host% -o pq_cuda_control%%k.exe || exit /b 1
    ) else (
        clang++ %flags% -DARITY=%%k %host% -o pq_cuda_prove%%k.exe || exit /b 1
        if not "%1"=="host" nvcc -std=c++17 -O3 -arch=sm_86 -DARITY=%%k --cubin kernels.cu -o kernels%%k.cubin || exit /b 1
    )
)
"""
    p.write_text(s)
