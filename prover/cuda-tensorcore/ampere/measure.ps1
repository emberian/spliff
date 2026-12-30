# Run through with_lock.ps1 from the staged directory.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
foreach ($key in 'SPLIFF_CHECK_TRACE','SPLIFF_SCALAR_B4','SPLIFF_CPU_CAP','SPLIFF_POP_BIN','CONE_PROFILE') {
    if (Test-Path "Env:$key") { throw "unexpected override $key" }
}
$idle = 0
while ($idle -lt 4) {
    $sample = nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
    if ($LASTEXITCODE -or $sample -notmatch '^(\d+),\s*(\d+)$') { throw 'GPU counters unavailable' }
    if ([int]$Matches[1] -le 2 -and [int]$Matches[2] -lt 1450 -and
        -not (nvidia-smi | Select-String '\sC\s+')) {
        $idle++
    } else {
        $idle = 0
    }
    Start-Sleep -Milliseconds 1000
}
"Idle GPU sample $sample"
& .\bench.ps1 -Out results -Trials 7 -Phase prove -Lean
