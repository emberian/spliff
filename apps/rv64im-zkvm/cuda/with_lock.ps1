# Run inside a dedicated staging directory immediately below the shared pool.
param([Parameter(Mandatory=$true)][string]$Script)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$path = Join-Path (Split-Path -Parent $PSScriptRoot) "gpu_bench.lock"
while ($true) {
    try {
        $handle = [IO.File]::Open($path, 'OpenOrCreate', 'ReadWrite', 'None')
        break
    } catch [IO.IOException] {
        if (($_.Exception.HResult -band 65535) -notin 32, 33) { throw }
        Start-Sleep -Seconds 2
    }
}
try {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Script
    exit $LASTEXITCODE
} finally {
    $handle.Dispose()
}
