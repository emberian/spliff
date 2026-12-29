@echo off
setlocal
set "PATH=%ProgramFiles%\LLVM\bin;%PATH%"
set "OMP_NUM_THREADS=8"
set "CUDA_CACHE_DISABLE=1"
set "TMP=%CD%"
set "TEMP=%CD%"
for %%g in (fibonacci ram_pointer_chase sha256_guest chain50) do (
  echo %%g
  rv cuda %%g.bin %%g.claim %%g.proof 1048576 || exit /b 1
  for /L %%i in (1,1,5) do check %%g.claim %%g.proof || exit /b 1
)
