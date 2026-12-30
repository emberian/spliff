param([int]$Trials=5,[switch]$Stream,[string]$LinuxWork="")
$ErrorActionPreference='Stop'
$env:PATH="$env:ProgramFiles\LLVM\bin;$env:PATH"
$env:OMP_NUM_THREADS='8'
$env:CUDA_CACHE_DISABLE='1'
$handle=$null
$path=Join-Path (Split-Path $PSScriptRoot -Parent) "gpu_bench.lock"
while ($null -eq $handle) {
    try {
        $handle=[IO.File]::Open($path,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
    } catch [IO.IOException] { Start-Sleep -Milliseconds 750 }
}
try {
    $n=0
    while ($n -lt 4) {
        $sample=nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
        $split=$sample.Split(',')
        if ([int]$split[0] -le 2 -and [int]$split[1] -lt 1450 -and -not (nvidia-smi | Select-String '\sC\s+')) { $n++ } else { $n=0 }
        Start-Sleep -Milliseconds 950
    }
    "Exclusive GPU lock, idle sample $sample"
    if ($LinuxWork) {
        wsl.exe -d Ubuntu --cd $LinuxWork -- bash ./run_linux.sh $Trials
        if ($LASTEXITCODE -ne 0) { Write-Error "exit $LASTEXITCODE" }
        exit 0
    }
    foreach ($slot in 482658242,482653434) {
        if ($Stream) { .\slot60.exe $slot $Trials trials stream }
        else { .\slot60.exe $slot $Trials trials }
        if ($LASTEXITCODE -ne 0) { Write-Error "exit $LASTEXITCODE" }
    }
} finally { $handle.Dispose() }
