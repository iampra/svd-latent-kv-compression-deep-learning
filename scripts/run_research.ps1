<# Sequential, resumable CPU research pilots. Run from an idle repository. #>
[CmdletBinding()]
param([string]$Python = '.\.venv\Scripts\python.exe', [switch]$AnalyzeOnly)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
try {
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw "Python executable does not exist: $Python"
    }
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
    $null = New-Item -ItemType Directory -Force -Path 'results/research/logs'
    function Invoke-Study {
        param([string]$Name, [string]$Output, [string[]]$Arguments)
        if (Test-Path -LiteralPath (Join-Path $Output 'completion.json')) {
            Write-Host "Skipping completed study: $Name"
            return
        }
        Write-Host "Starting/resuming $Name"
        # PS 5.1 treats ordinary native stderr as ErrorRecord objects. Use the
        # process exit code, including for actual failures, as the signal.
        $ErrorActionPreference = 'Continue'
        & $pythonPath -u @Arguments 2>&1 | Tee-Object -FilePath "results/research/logs/$Name-resume.log"
        if ($LASTEXITCODE -ne 0) { throw "$Name failed; inspect its retained log." }
        if (-not (Test-Path -LiteralPath (Join-Path $Output 'completion.json'))) {
            throw "$Name exited without a completion record."
        }
    }
    if (-not $AnalyzeOnly) {
        Invoke-Study 'math-parent' 'results/research/math-parent-cpu' @('-m', 'research.run_text', '--config', 'configs/research/math_parent_cpu.json')
        Invoke-Study 'deepseek-distill' 'results/research/deepseek-distill-cpu-gate2' @('-m', 'research.run_text', '--config', 'configs/research/deepseek_distill_cpu.json')
        Invoke-Study 'audio' 'results/research/audio-whisper-tiny' @('-m', 'research.run_audio')
        Invoke-Study 'video' 'results/research/video-smolvlm2' @('-m', 'research.run_video')
        Invoke-Study 'reasoning-parent' 'results/research/reasoning-parent' @('-m', 'research.run_reasoning', '--config', 'configs/research/math_parent_cpu.json', '--output', 'results/research/reasoning-parent')
        Invoke-Study 'reasoning-distill' 'results/research/reasoning-distill' @('-m', 'research.run_reasoning', '--config', 'configs/research/deepseek_distill_cpu.json', '--output', 'results/research/reasoning-distill')
        Invoke-Study 'math-budget75-ablation' 'results/research/math-parent-budget75-ablation' @('-m', 'research.run_ablation')
    }
    & $pythonPath -m research.analyze
    if ($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
} finally { Pop-Location }
