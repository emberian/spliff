# Run from a staged directory. No shared CUDA or compiler caches.
param([ValidateSet("build","host","kernels","sample","bench","check","info","test")][string]$Task="info",
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Guest="fibonacci",
      [ValidateRange(1,30)][int]$Trials=5,[ValidateRange(1,16777216)][int]$Cycles=1048576,[switch]$Spans,[ValidateSet("","check","host")][string]$Replay="")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PATH="$env:ProgramFiles\LLVM\bin;"+$env:PATH
$env:TEMP=$env:TMP=$PSScriptRoot
$env:CUDA_CACHE_DISABLE="1"
$env:OMP_NUM_THREADS="8"
$env:OMP_WAIT_POLICY="ACTIVE"
$env:KMP_AFFINITY="disabled"
if ($Spans) { $env:RV_PROFILE="1" }
if ($Replay) { $env:RV_REPLAY=$Replay }
function Invoke-Program([string]$File,[string]$Parameters,[int]$Timeout=45000) {
    $info=New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName=if ($File.StartsWith(".")) { Join-Path $PSScriptRoot $File } else { $File }
    $info.WorkingDirectory=$PSScriptRoot
    $info.Arguments=$Parameters
    $info.UseShellExecute=$false
    $job=[System.Diagnostics.Process]::Start($info)
    if (!$job.WaitForExit($Timeout)) {
        & taskkill.exe /F /T /PID $job.Id | Out-Null
        throw "timeout $File $Parameters"
    }
    if ($job.ExitCode -ne 0) {throw "failed $File $Parameters"}
    $job.Dispose()
}
function Show-Device {
    Invoke-Program "nvidia-smi.exe" "--query-gpu=name,utilization.gpu,memory.used,memory.free,temperature.gpu,pcie.link.width.current,pcie.link.gen.current,pcie.link.gen.max --format=csv" 5000
}
if ($Task -eq "info") { Show-Device; exit }
if ($Task -in "build","host","kernels") {
    Invoke-Program $env:ComSpec "/d /c build.cmd $Task" 105000
    exit
}
if ($Task -eq "check") { Invoke-Program ".\check.exe" "$Guest.claim $Guest.proof"; exit }
if ($Task -eq "test") {
    Invoke-Program ".\rv.exe" "cuda $Guest.bin $Guest.claim $Guest.proof $Cycles"
    Invoke-Program ".\check.exe" "$Guest.claim $Guest.proof"
    exit
}
Show-Device
$guests = if ($Task -eq "bench") { "fibonacci","sha256_guest","ram_pointer_chase","chain50" } else { $Guest }
foreach($g in $guests) {
    Write-Output "GUEST $g"
    Invoke-Program ".\rv.exe" "warm $g.bin $g.claim $g.proof $Cycles $Trials" 90000
    for ($i=0; $i -le $Trials; $i++) {
        $n = if ($Task -eq "bench") {5} else {1}
        for ($j=0; $j -lt $n; $j++) {
            Invoke-Program ".\check.exe" "$g.claim-$i $g.proof-$i"
        }
    }
}
Show-Device
