param(
    [int]$Epoch = 44,
    [string]$RunName = "roll_jepa_40tasks",
    [int]$Workers = 6,
    [string[]]$Suites = @("libero_goal", "libero_spatial", "libero_object", "libero_10"),
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Repo ".venv-win\Scripts\python.exe"
$Config = Join-Path $Repo "checkpoints\$RunName\config_roll_jepa.yaml"
$Checkpoint = Join-Path $Repo "checkpoints\$RunName\checkpoint_epoch_$Epoch.pt"
if (-not (Test-Path -LiteralPath $Config)) { throw "Missing run config: $Config" }
if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Missing checkpoint: $Checkpoint" }
if (-not (Test-Path -LiteralPath $Python)) { throw "Missing Python environment: $Python" }

$env:MUJOCO_GL = "glfw"
$env:LIBERO_HOME = "D:\roll-jepa-render\LIBERO-master"
$env:LIBERO_CONFIG_PATH = Join-Path $Repo "reproduction\win_libero_config"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
Remove-Item Env:PYOPENGL_PLATFORM -ErrorAction SilentlyContinue

$LogRoot = Join-Path $Repo "log\rollout_roll_jepa\$RunName"
$LogDir = Join-Path $Repo "reproduction\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location -LiteralPath $Repo

foreach ($Suite in $Suites) {
    $OutputDir = Join-Path $LogRoot "$Suite\checkpoint_epoch_$Epoch"
    $SummaryPath = Join-Path $OutputDir "success_rates.json"
    $AlreadyComplete = $false
    if ((Test-Path -LiteralPath $SummaryPath) -and -not $Force) {
        $Existing = Get-Content -LiteralPath $SummaryPath -Raw | ConvertFrom-Json
        $AlreadyComplete = $Existing.complete -and ($Existing.total_episodes -eq 500) -and ($Existing.total_skipped_episodes -eq 0)
    }
    if ($AlreadyComplete) {
        Write-Output "[skip] $Suite epoch $Epoch already complete"
        continue
    }
    Write-Output "[eval] $Suite epoch $Epoch workers $Workers at $((Get-Date).ToString('o'))"
    & $Python -u eval_parallel_roll_jepa.py `
        --config $Config `
        --checkpoint $Checkpoint `
        --task_suite $Suite `
        --num_workers $Workers `
        --chunk_timeout 0 `
        --num_trials 50 `
        --seed 8 `
        --no_video `
        --output_dir $OutputDir `
        2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eval_${Suite}_epoch_${Epoch}.log")
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed for $Suite epoch $Epoch (exit $LASTEXITCODE)"
    }
}

& $Python (Join-Path $Repo "reproduction\summarize_results.py") --run-name $RunName --epoch $Epoch
if ($LASTEXITCODE -ne 0) { throw "Result aggregation failed" }
