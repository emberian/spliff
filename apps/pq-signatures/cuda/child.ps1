# Shared by measure.ps1 and controls.ps1. Every child process has a wall limit.
$ErrorActionPreference = 'Stop'
foreach ($key in 'SPLIFF_POP_BIN','CONE_PROFILE') {
    if (Test-Path "Env:$key") { throw "unexpected override $key" }
}
# The OpenMP runtime is loaded from the compiler's directory.
$env:PATH = "$env:ProgramFiles\LLVM\bin;" + $env:PATH
$env:OMP_NUM_THREADS = '8'
$env:OMP_WAIT_POLICY = 'ACTIVE'
$env:KMP_AFFINITY = 'disabled'
$env:CUDA_CACHE_DISABLE = '1'
$env:TEMP = $env:TMP = $PSScriptRoot
$profiles = 'leanxmss-blake3','leanxmss-sha256','slh-dsa-64'
function Get-Arity([string]$Profile) { if ($Profile -eq 'slh-dsa-64') { 512 } else { 1024 } }
function Start-Child([string]$Exe, [string]$Arguments, [int]$Seconds = 120) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = Join-Path $PSScriptRoot $Exe
    $info.WorkingDirectory = $PSScriptRoot
    $info.Arguments = $Arguments
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $p = [System.Diagnostics.Process]::Start($info)
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    if (!$p.WaitForExit($Seconds * 1000)) { $p.Kill(); throw "timeout $Exe $Arguments" }
    $p.WaitForExit()
    $result = [pscustomobject]@{ Status = $p.ExitCode; Output = $out.Result; Error = $err.Result }
    $p.Dispose()
    $result
}
function Wait-Idle {
    # Four consecutive quiet samples, or give up after five minutes.
    $idle = 0
    for ($i = 0; $idle -lt 4; $i++) {
        if ($i -ge 300) { throw "device stayed busy: $sample" }
        $sample = nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
        if ($LASTEXITCODE -or $sample -notmatch '^(\d+),\s*(\d+)$') { throw 'GPU counters unavailable' }
        if ([int]$Matches[1] -le 2 -and [int]$Matches[2] -lt 1450 -and
            -not (nvidia-smi | Select-String '\sC\s+')) { $idle++ } else { $idle = 0 }
        Start-Sleep -Milliseconds 1000
    }
    "IDLE,$($sample -replace '\s','')"
}
