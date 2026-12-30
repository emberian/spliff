# Run through with_lock.ps1 from the staged directory. One process per
# workload writes a cold proof 0 and warm proofs 1 to 5 into results.
Set-Location -LiteralPath $PSScriptRoot
. .\child.ps1
New-Item -ItemType Directory results | Out-Null
foreach ($w in $profiles) {
    $idle = Wait-Idle
    $run = Start-Child "pq_cuda_prove$(Get-Arity $w).exe" "$w $w.batch results\$w 5" 300
    if ($run.Status -ne 0) { throw "failed $w $($run.Error)" }
    [IO.File]::AppendAllText("$PSScriptRoot\results\runs.csv", "$idle`n" + $run.Output)
    $run.Output
}
