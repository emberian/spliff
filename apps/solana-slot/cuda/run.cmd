@echo off
setlocal
set "PATH=%ProgramFiles%\LLVM\bin;%PATH%"
set "OMP_NUM_THREADS=8"
set "CUDA_CACHE_DISABLE=1"
set "TMP=%CD%"
set "TEMP=%CD%"
prove_cuda.exe %*
