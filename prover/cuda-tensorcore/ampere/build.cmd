@echo off
setlocal
set "TMP=%CD%"
set "TEMP=%CD%"
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "PATH=%ProgramFiles%\LLVM\bin;%CUDA%\bin;%PATH%"
set "OMP_NUM_THREADS=8"
set "flags=-I. -std=c++20 -O3 -march=native -fopenmp -fno-strict-aliasing -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS"
set "objs=public_hash.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o blake3_sse41_x86-64_unix.o -lbcrypt"
if "%1"=="gpu" goto gpu
if "%1"=="kernels" goto kernels
if "%1"=="traces" goto traces
clang -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_AVX512 -c public_hash.c blake3_dispatch.c blake3_portable.c blake3_avx2_x86-64_unix.S blake3_sse41_x86-64_unix.S || exit /b 1
set "cap="
if exist compact36.hpp (
    clang++ %flags% -DARITY=256 cap_keys.cpp %objs% -o cap_keys.exe || exit /b 1
    cap_keys.exe > cap_keys.bin || exit /b 1
    clang -c cap_keys.S -o cap_keys.o || exit /b 1
    set "cap=-DCAP_EMBEDDED cap_keys.o"
)
for %%k in (256 1024) do (
    clang++ %flags% -DARITY=%%k parameters.cpp %objs% -o parameters.exe || exit /b 1
    parameters.exe > build\parameters.bin || exit /b 1
    clang -c params.S -o params%%k.o || exit /b 1
    clang++ %flags% -DARITY=%%k -DVERIFIER_ONLY %cap% main.cpp params%%k.o %objs% -o verify%%k.exe || exit /b 1
)
if "%1"=="verify" exit /b 0
:gpu
for %%k in (256 1024) do (
    clang++ %flags% -DARITY=%%k -DCUDA_PROVER -I"%CUDA%\include" main.cpp params%%k.o %objs% -L"%CUDA%\lib\x64" -lcuda -o prove%%k.exe || exit /b 1
)
if "%1"=="gpu" exit /b 0
:kernels
for %%k in (256 1024) do (
    nvcc -std=c++17 -O3 -arch=sm_86 -DARITY=%%k --cubin kernels.cu -o kernels%%k.cubin || exit /b 1
)
if "%1"=="kernels" exit /b 0
:traces
rem Use LLVM for the large straight-line programs, then the same NVIDIA assembler.
clang++ -std=c++17 -O2 -x cuda --cuda-gpu-arch=sm_86 --cuda-device-only -nocudainc -nocudalib -S lean_trace.cu -o traces.ptx || exit /b 1
ptxas -arch=sm_86 -O3 traces.ptx -o traces.cubin || exit /b 1
