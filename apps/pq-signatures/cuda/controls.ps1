# Run through with_lock.ps1 from the staged directory after build.cmd,
# build.cmd control and controls.py batches. Each workload yields one valid
# proof and three written by the control build from invalid batches.
Set-Location -LiteralPath $PSScriptRoot
. .\child.ps1
New-Item -ItemType Directory controls | Out-Null
foreach ($w in $profiles) {
    $k = Get-Arity $w
    $run = Start-Child "pq_cuda_prove$k.exe" "$w $w.batch controls\$w 0"
    if ($run.Status -ne 0) { throw "failed $w $($run.Error)" }
    $run = Start-Child "pq_cuda_control$k.exe" "$w $w.batch controls\$w-valid 0"
    if ($run.Status -ne 1 -or $run.Error -notmatch '^REJECT negative control requires an invalid batch') {
        throw "control build accepted a valid batch for $w"
    }
    foreach ($name in 'forged','sibling','swapped') {
        $run = Start-Child "pq_cuda_prove$k.exe" "$w $w-$name.batch controls\$w-refused-$name 0"
        if ($run.Status -ne 1 -or $run.Error -notmatch '^REJECT signature relation') {
            throw "prover did not refuse $w $name"
        }
        $run = Start-Child "pq_cuda_control$k.exe" "$w $w-$name.batch controls\$w-$name 0"
        if ($run.Status -ne 0) { throw "control build failed for $w $name $($run.Error)" }
        "CONTROL,$w,$name,prover refused,control proof written"
    }
    if (@(Get-ChildItem controls -Filter "$w-*").Count -ne 8) { throw "unexpected files for $w" }
}
