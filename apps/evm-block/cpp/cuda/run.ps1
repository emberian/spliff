# Run from a build directory directly under the shared pool.
param([Parameter(Mandatory=$true)][string]$Program,
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
$ErrorActionPreference = 'Stop'
$env:TMP = $PSScriptRoot
$env:TEMP = $PSScriptRoot
$env:CUDA_CACHE_DISABLE = '1'
$env:OMP_NUM_THREADS = '8'
Set-Location $PSScriptRoot
$path = Join-Path (Split-Path $PSScriptRoot) 'gpu_bench.lock'
$lock = [IO.File]::Open($path, 'CreateNew', 'ReadWrite', 'None')
try {
    $os = Get-CimInstance Win32_OperatingSystem
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    $busy = nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or !$busy -or $null -eq $cpu) { throw 'Missing utilization counters' }
    Write-Output "Uptime $((Get-Date) - $os.LastBootUpTime) CPU $cpu% GPU $busy%"
    if ($cpu -gt 10 -or [int]$busy -gt 5) { throw 'Busy device' }
    & (Join-Path $PSScriptRoot $Program) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Exit code $LASTEXITCODE" }
} finally {
    $lock.Dispose()
    [IO.File]::Delete($path)
}
