# Windows PM60 smoke run. Use with_lock.ps1 in the staged PM60 directory.
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PATH="$env:ProgramFiles\LLVM\bin;$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;"+$env:PATH
$env:TEMP=$env:TMP=$PSScriptRoot
$env:OMP_NUM_THREADS="8"
$env:OMP_WAIT_POLICY="PASSIVE"
$env:CUDA_CACHE_DISABLE="1"
& .\build.cmd build
if ($LASTEXITCODE) { exit $LASTEXITCODE }
foreach ($n in 16384,1048576) {
    & .\rv.exe hybrid fibonacci.elf "fib$n.claim" "fib$n.proof" $n
    if ($LASTEXITCODE) { throw "prover $LASTEXITCODE" }
    & .\check.exe fibonacci.elf "fib$n.claim" "fib$n.proof"
    if ($LASTEXITCODE) { throw "verify $LASTEXITCODE" }
}
