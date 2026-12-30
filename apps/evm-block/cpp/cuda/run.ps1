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
$lock = $null
$deadline = (Get-Date).AddMinutes(30)
while (!$lock) {
    try {
        $lock = [IO.File]::Open($path, 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [IO.IOException] {
        if (!(Test-Path $path) -or (Get-Date) -ge $deadline) { throw }
        Start-Sleep -Milliseconds 500
    }
}
try {
    $os = Get-CimInstance Win32_OperatingSystem
    $deadline = (Get-Date).AddMinutes(5)
    while (Get-Process -Name prove -ErrorAction SilentlyContinue) {
        if ((Get-Date) -ge $deadline) { throw 'Busy host' }
        Start-Sleep -Seconds 5
    }
    do {
        $cpu = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
        $busy = nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or !$busy -or $null -eq $cpu) { throw 'Missing utilization counters' }
        Write-Output "Uptime $((Get-Date) - $os.LastBootUpTime) CPU $cpu% GPU $busy%"
        if ($cpu -le 10 -and [int]$busy -le 5) { break }
        if ((Get-Date) -ge $deadline) { throw 'Busy device' }
        Start-Sleep -Seconds 3
    } while ($true)
    if ($Program -in 'blocks','verify') {
        $verify = $Program -eq 'verify'
        if ($verify) {
            $env:OMP_NUM_THREADS = '1'
            # The verifier inherits one logical processor from its parent.
            [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]16
            $exe = 'verify_evm_block.exe'
            $expected = '^ACCEPT '
            $runs = 5
        } else {
            foreach ($test in 'test_layout.exe','test_cascade.exe') {
                & (Join-Path $PSScriptRoot $test)
                if ($LASTEXITCODE -ne 0) { throw "$test failed" }
            }
            $exe = 'prove_evm_block.exe'
            $expected = 'PROVED_AND_VERIFIED.*backend=CUDA'
            $runs = 3
        }
        foreach ($i in 1..$runs) {
            foreach ($number in 26651203,26652316) {
                $base = "$number-$i"
                $files = $base
                $options = "emitted $number $base.pub $base.spliff"
                if ($verify) {
                    $base = "verify-$base"
                    $files = "proofs\$number"
                    $options = "emitted $files.pub $files.spliff"
                }
                # Keep the original process handle open for exit and timing data.
                $p = New-Object System.Diagnostics.Process
                $p.StartInfo.FileName = Join-Path $PSScriptRoot $exe
                $p.StartInfo.WorkingDirectory = $PSScriptRoot
                $p.StartInfo.Arguments = $options
                $p.StartInfo.UseShellExecute = $false
                $p.StartInfo.RedirectStandardOutput = $true
                $p.StartInfo.RedirectStandardError = $true
                if (!$p.Start()) { throw "Cannot start $base" }
                $started = $p.StartTime
                $stdout = $p.StandardOutput.ReadToEndAsync()
                $stderr = $p.StandardError.ReadToEndAsync()
                $peak = 0L
                $interval = if ($verify) { 5 } else { 50 }
                while (!$p.WaitForExit($interval)) {
                    $p.Refresh()
                    $peak = [Math]::Max($peak, $p.PeakWorkingSet64)
                }
                $p.WaitForExit()
                [IO.File]::WriteAllText((Join-Path $PSScriptRoot "$base.out"), $stdout.Result)
                [IO.File]::WriteAllText((Join-Path $PSScriptRoot "$base.log"), $stderr.Result)
                if ($p.ExitCode -ne 0 -or $stdout.Result -notmatch $expected) {
                    throw "Failed $base with status $($p.ExitCode). Check $base.log"
                }
                Write-Output (($stdout.Result -split '\r?\n' | Where-Object {
                    $_ -match 'ACCEPT |PROVED_AND_VERIFIED|TIMINGS_MS|PROVE_STAGES_MS'
                }) -join "`n")
                $ms = ($p.ExitTime - $started).TotalMilliseconds
                $bytes = (Get-Item "$files.spliff").Length
                Write-Output "$base wall_ms=$ms peak_working_set_bytes=$peak proof_bytes=$bytes"
                $p.Dispose()
            }
        }
    } else {
        & (Join-Path $PSScriptRoot $Program) @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Exit code $LASTEXITCODE" }
    }
} finally {
    # A sibling can acquire the same file immediately after Dispose.
    $lock.Dispose()
}
