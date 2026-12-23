# Build, flash, record and summarise one benchmark. Run from the ESP-IDF 5.5 PowerShell.
#   .\run.ps1 -Bench memory_bandwidth
#   .\run.ps1 -Bench tflite_placement -Cache 64 -Rounds 10
#   .\run.ps1 -Bench cache_counters -Port COM5
#   .\run.ps1 -Bench camera_inference -BuildOnly      compile only, no board needed
param(
    [ValidateSet('memory_bandwidth', 'memory_vs_compute', 'tflite_placement', 'cache_counters', 'camera_inference')]
    [string]$Bench = 'memory_bandwidth',
    [ValidateSet(32, 64)][int]$Cache = 32,      # data cache size in KB
    [string]$Port = 'COM3',
    [ValidateRange(1, 1000)][int]$Rounds = 3,   # not used by the two memory benchmarks
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$proj = Join-Path $root $Bench
if (!(Get-Command idf.py -ErrorAction SilentlyContinue)) {
    throw 'idf.py not found. Open the ESP-IDF PowerShell and run this again.'
}
# The ESP-IDF Python already contains pyserial, which capture.py needs.
$py = 'python'
if ($env:IDF_PYTHON_ENV_PATH) {
    foreach ($p in @('Scripts\python.exe', 'bin/python')) {
        $c = Join-Path $env:IDF_PYTHON_ENV_PATH $p
        if (Test-Path $c) { $py = $c; break }
    }
}
$b = "build_c$Cache"
$idf = @('-B', $b, '-D', "SDKCONFIG=$b/sdkconfig", '-D', "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.cache$Cache")
if ($Bench -notlike 'memory_*') { $idf += @('-D', "EXP_ROUNDS=$Rounds") }
Push-Location $proj
try {
    & idf.py @idf build
    if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
    if ($BuildOnly) { Write-Host 'Build OK.'; return }
    & idf.py @idf -p $Port flash
    if ($LASTEXITCODE -ne 0) { throw "Flash failed. Close any program using $Port, then retry." }
    $csv = Join-Path $proj ("results/{0}_c{1}_{2}.csv" -f $Bench, $Cache, (Get-Date -Format 'yyyyMMdd_HHmmss'))
    & $py "$root/tools/capture.py" $Port $csv
    if ($LASTEXITCODE -ne 0) { throw 'Capture failed or the firmware reported an error. See the message above.' }
    & $py "$root/tools/summarize.py" $csv
} finally { Pop-Location }
