# Run in a staged build directory. All child processes have wall limits.
param([string]$Out="results", [int]$Trials=7, [int]$Verify=7,[switch]$Lean,
      [ValidateSet('all','prove','verify')][string]$Phase="all")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
if($Out -notmatch '^[A-Za-z0-9_-]+$' -or $Trials -lt 1 -or $Trials -gt 16 -or
   $Verify -lt 1 -or $Verify -gt 31){throw "invalid benchmark settings"}
$env:PATH="$env:ProgramFiles\LLVM\bin;"+$env:PATH
$env:TEMP=$env:TMP=$PSScriptRoot
$env:CUDA_CACHE_DISABLE="1"
$env:OMP_NUM_THREADS="8"
$env:OMP_WAIT_POLICY="ACTIVE"
$env:KMP_AFFINITY="disabled"
$works = 'sha16','sha64','simon','blake3'
if ($Lean) { $works = Get-Content works.txt }
function Measure-Program([string]$Exe,[string]$Arguments,[string]$Log) {
    $info=New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName=Join-Path $PSScriptRoot $Exe
    $info.WorkingDirectory=$PSScriptRoot
    $info.Arguments=$Arguments
    $info.UseShellExecute=$false
    $info.RedirectStandardOutput=$true
    $p=[System.Diagnostics.Process]::Start($info)
    $lines=$p.StandardOutput.ReadToEndAsync()
    if(!$p.WaitForExit(45000)){ $p.Kill(); throw "timeout $Exe $Arguments" }
    if($p.ExitCode -ne 0){throw "failed $Exe $Arguments $($lines.Result)"}
    [IO.File]::AppendAllText("$PSScriptRoot\$Out\$Log",$lines.Result)
    $p.Dispose()
}
if($Phase -ne "verify") {
    New-Item -ItemType Directory $Out | Out-Null
    foreach($k in 256,1024) {
        foreach($w in $works) {
            "$w K=$k"
            Measure-Program "prove$k.exe" "bench $w both $Trials $Out\$k-$w" "runs.csv"
        }
    }
    $vectors = Get-Content vectors.sha256
    if($Lean){ $vectors += Get-Content lean.sha256 }
    $expected = 4 * $works.Count
    if($vectors.Count -ne $expected -or (($vectors | ForEach-Object { ($_ -split '  ')[1] }) |
        Sort-Object -Unique).Count -ne $expected){ throw "incomplete known-answer vectors" }
    foreach($line in $vectors) {
        $parts=$line -split '  '
        $name=$parts[1] -replace '^([^.]+)\.', '$1-kat.'
        if((Get-FileHash "$Out\$name").Hash -ne $parts[0]){ throw "KAT $name" }
    }
    "$expected known-answer proofs match"
}
if($Phase -ne "prove") {
    if(Test-Path "$Out\verify.csv"){throw "existing verification results"}
    foreach($k in 256,1024) {
        foreach($w in $works) {
            foreach($arm in 'spliff','fastbool') {
                for($i=0;$i -lt $Verify;$i++) {
                    $t=1+($i%$Trials)
                    Measure-Program "verify$k.exe" "check $w $arm 0 $Out\$k-$w-$t.$arm.proof $Out\$k-$w.public" "verify.csv"
                }
            }
        }
    }
}
