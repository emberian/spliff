@echo off
setlocal
set "TMP=%CD%"
set "TEMP=%CD%"
set "CUDA_CACHE_DISABLE=1"
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%ProgramFiles%\LLVM\bin;%CUDA_PATH%\bin;%PATH%"
if "%1"=="kernels" goto kernels
if "%1"=="host" goto host
clang -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c blake3_avx2_x86-64_unix.S blake3_sse41_x86-64_unix.S || exit /b 1
:host
clang++ -std=c++20 -O3 -march=native -fopenmp -fno-strict-aliasing -DSLOT_CUDA -D_CRT_SECURE_NO_WARNINGS -I. -I"%CUDA_PATH%\include" main.cpp blake3.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o blake3_sse41_x86-64_unix.o -lbcrypt -L"%CUDA_PATH%\lib\x64" -lcuda -Xlinker /stack:33554432 -o prove_cuda.exe || exit /b 1
if "%1"=="host" exit /b 0
:kernels
nvcc -std=c++17 -O3 -arch=sm_86 -DARITY=256 --cubin kernels.cu -o slot.cubin || exit /b 1
