@echo off
setlocal
cd /d "%~dp0"
set "TEMP=%CD%"
set "TMP=%CD%"
set "CUDA_CACHE_DISABLE=1"
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
nvcc -std=c++17 -arch=sm_86 -O3 -DARITY=256 --shared --cudart static osaka.cu -o osaka.dll || exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c++20 /EHsc bench.cpp osaka.lib /Fe:bench.exe || exit /b 1
