# Invoke via with_lock.ps1 in a staged directory containing the guest ELFs.
param([ValidateRange(3,30)][int]$Trials=3, [switch]$Build)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PATH="$env:ProgramFiles\LLVM\bin;"+$env:PATH
$env:TEMP=$env:TMP=$PSScriptRoot
$env:OMP_NUM_THREADS="8"
$env:OMP_WAIT_POLICY="ACTIVE"
$env:KMP_AFFINITY="disabled"
$env:CUDA_CACHE_DISABLE="1"
if ($Build -or !(Test-Path .\rv.exe) -or !(Test-Path .\rv.cubin)) {
    & .\build.cmd build
    if ($LASTEXITCODE) { throw "build failed" }
}
$failed = @()
foreach ($n in 1048576,8388608,16777216) {
    foreach ($g in "fibonacci","sha256_guest","chain50","ram_pointer_chase") {
        $stem = "$g-$n"
        Write-Output "GUEST $g $n"
        & .\rv.exe warm "$g.elf" "$stem.claim" "$stem.proof" $n $Trials
        if ($LASTEXITCODE) { Write-Output "ERROR $stem $LASTEXITCODE"; $failed += $stem }
    }
}
if ($failed.Count) { throw "failed $failed" }
