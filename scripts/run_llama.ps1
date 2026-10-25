<#
.SYNOPSIS
Run Llama experiments on Windows with persistent logs, or validate with -SmokeOnly.
.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_llama.ps1 -Python .venv-llama/Scripts/python.exe -Calibration calibration.json -Evaluation heldout.json
.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_llama.ps1 -Python .venv-llama/Scripts/python.exe -SmokeOnly
#>
[CmdletBinding()]
param(
    [string]$Calibration,
    [string]$Evaluation,
    [ValidateSet('both', '1b', '3b')][string]$Models = 'both',
    [ValidatePattern('^(auto|cpu|cuda(:[0-9]+)?)$')][string]$Device = 'auto',
    [string]$Python = 'python',
    [string]$OutputDir = 'results/llama/runs',
    [switch]$SmokeOnly
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Python -PathType Leaf) {
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
} elseif ($Python -match '[\\/]' -or [System.IO.Path]::IsPathRooted($Python)) {
    throw "Python executable does not exist: '$Python'. Supply the path to your existing venv's Scripts\python.exe."
} else {
    $pythonCommand = Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python executable not found: '$Python'. Supply -Python with the path to your venv's Scripts\python.exe."
    }
    $pythonPath = $pythonCommand.Source
}
$outputParent = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
if (-not $SmokeOnly) {
    if (-not $Calibration -or -not $Evaluation) {
        throw 'Supply -Calibration and -Evaluation token JSON paths, or use -SmokeOnly.'
    }
    foreach ($dataPath in @($Calibration, $Evaluation)) {
        if (-not (Test-Path -LiteralPath $dataPath -PathType Leaf)) {
            throw "Token JSON file does not exist: '$dataPath'. Prepare the calibration/evaluation files first, or use -SmokeOnly to validate without data."
        }
    }
    $Calibration = (Resolve-Path -LiteralPath $Calibration).Path
    $Evaluation = (Resolve-Path -LiteralPath $Evaluation).Path
}
$repoRoot = Split-Path -Parent $PSScriptRoot
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$runDir = Join-Path $outputParent ('llama-' + $stamp + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
$null = New-Item -ItemType Directory -Path (Join-Path $runDir 'logs') -Force
$previousUnbuffered = $env:PYTHONUNBUFFERED
$previousTokenizers = $env:TOKENIZERS_PARALLELISM
$env:PYTHONUNBUFFERED = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$transcriptStarted = $false

function Invoke-CheckedPython {
    param([string[]]$Arguments, [string]$LogPath)
    # Python libraries use stderr for ordinary progress messages, including on
    # Windows PowerShell 5.1. Treat the exit code as the success/failure signal.
    $ErrorActionPreference = 'Continue'
    if ($LogPath) {
        & $pythonPath @Arguments 2>&1 | Tee-Object -FilePath $LogPath
    } else {
        & $pythonPath @Arguments 2>&1 | ForEach-Object { Write-Host $_ }
    }
    $nativeExit = $LASTEXITCODE
    if ($nativeExit -ne 0) {
        throw "Python exited with code $nativeExit. Outputs and logs: $runDir"
    }
}

Push-Location -LiteralPath $repoRoot
try {
    $null = Start-Transcript -LiteralPath (Join-Path $runDir 'run.log')
    $transcriptStarted = $true
    Write-Host "Run directory: $runDir"
    Write-Host "Python: $pythonPath"
    $modelList = if ($Models -eq 'both') { @('1b', '3b') } else { @($Models) }
    if (-not $SmokeOnly) {
        Invoke-CheckedPython -Arguments (@('-u', '-m', 'runner.llama_preflight', $Device, $Calibration, $Evaluation, $runDir) + $modelList)
        $Device = (Get-Content -LiteralPath (Join-Path $runDir 'device.txt') -Raw).Trim()
    }
    Write-Host 'Running CPU correctness tests and smoke validation...'
    Invoke-CheckedPython -Arguments @('-m', 'pytest', 'tests/allocation', 'tests/llama', '-q')
    Invoke-CheckedPython -Arguments @('-u', '-m', 'runner.llama', 'smoke', '--output', (Join-Path $runDir 'smoke'))
    if (-not $SmokeOnly) {
        foreach ($model in $modelList) {
            Write-Host "Starting $model on $Device"
            $arguments = @('-u', '-m', 'runner.llama', 'run',
                '--config', (Join-Path $runDir "configs/$model.json"),
                '--calibration', $Calibration, '--evaluation', $Evaluation,
                '--output', (Join-Path $runDir $model), '--device', $Device)
            Invoke-CheckedPython -Arguments $arguments -LogPath (Join-Path $runDir "logs/$model.log")
        }
    }
    Write-Host "Completed. Results: $runDir"
} finally {
    if ($transcriptStarted) { $null = Stop-Transcript }
    Pop-Location
    $env:PYTHONUNBUFFERED = $previousUnbuffered
    $env:TOKENIZERS_PARALLELISM = $previousTokenizers
}
