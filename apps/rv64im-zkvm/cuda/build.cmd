@echo off
setlocal
set "TMP=%CD%"
set "TEMP=%CD%"
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "PATH=%ProgramFiles%\LLVM\bin;%CUDA%\bin;%PATH%"
set "flags=-std=c++20 -O3 -march=native -fopenmp -fno-strict-aliasing -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS"
set "objs=blake3.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o blake3_sse41_x86-64_unix.o -lbcrypt"
if "%1"=="kernels" goto kernels
clang -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c blake3_avx2_x86-64_unix.S blake3_sse41_x86-64_unix.S || exit /b 1
set "OMP_NUM_THREADS=8"
if exist pm60\block.cu goto pm60
clang++ %flags% -DCHECK_ONLY -DRV_RUNS cap_keys.cpp %objs% -o cap_keys.exe || exit /b 1
cap_keys.exe > cap_keys.bin || exit /b 1
clang -DRV_RUNS -c cap_keys.S -o cap_keys.o || exit /b 1
clang++ %flags% -DCHECK_ONLY -DCAP_EMBEDDED main.cpp cap_keys.o %objs% -o check.exe || exit /b 1
clang++ %flags% -I"%CUDA%\include" main.cpp %objs% -L"%CUDA%\lib\x64" -lcuda -o rv.exe || exit /b 1
if "%1"=="host" exit /b 0
:kernels
nvcc -std=c++17 -O3 -arch=sm_86 -DARITY=256 --cubin kernels.cu -o rv.cubin || exit /b 1
exit /b 0
:pm60
clang++ %flags% -DRV_PM60 -DCHECK_ONLY main.cpp %objs% -o check.exe || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_86 -c pm60\block.cu -o block.obj || exit /b 1
clang++ %flags% -DRV_PM60 -DRV_CPU_ONLY -DRV_PM60_IMMA main.cpp block.obj %objs% -L"%CUDA%\lib\x64" -lcudart -o rv.exe || exit /b 1
