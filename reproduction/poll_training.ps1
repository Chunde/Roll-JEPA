param(
    [int]$WaitSeconds = 0,
    [string]$RunName = "roll_jepa_40tasks"
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Log = Join-Path $Repo "reproduction\logs\train_${RunName}.log"
$Checkpoints = Join-Path $Repo "checkpoints\$RunName"
$Polls = Join-Path $Repo "reproduction\logs\training_polls.tsv"

function Get-Snapshot {
    $line = (Select-String -LiteralPath $Log -Pattern '^epoch=\d+ step=\d+ loss=' |
        Select-Object -Last 1).Line
    $epoch = 0
    $step = 0
    $loss = ""
    if ($line -match '^epoch=(\d+) step=(\d+) loss=([0-9.]+)') {
        $epoch = [int]$Matches[1]
        $step = [int]$Matches[2]
        $loss = $Matches[3]
    }
    $epochMeans = @(Select-String -LiteralPath $Log -Pattern '^epoch=\d+ mean_loss=' |
        ForEach-Object { $_.Line })
    $ck = (Get-ChildItem -LiteralPath $Checkpoints -Filter 'checkpoint_epoch_*.pt' `
        -ErrorAction SilentlyContinue | Sort-Object Name |
        ForEach-Object { $_.Name }) -join ','
    $gpu = (nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu `
        --format=csv,noheader)
    [pscustomobject]@{
        Time = Get-Date
        Epoch = $epoch
        Step = $step
        Loss = $loss
        Line = $line
        EpochMeans = $epochMeans
        Checkpoints = $ck
        Gpu = $gpu
    }
}

$a = Get-Snapshot
if ($WaitSeconds -gt 0) { Start-Sleep -Seconds $WaitSeconds }
$b = Get-Snapshot
if (-not (Test-Path -LiteralPath $Polls)) {
    Add-Content -LiteralPath $Polls -Value "time`tline`tgpu`tcheckpoints"
}
Add-Content -LiteralPath $Polls -Value (
    "$($b.Time.ToString('o'))`t$($b.Line)`t$($b.Gpu)`t$($b.Checkpoints)"
)
Write-Output "before $($a.Time.ToString('HH:mm:ss')) epoch=$($a.Epoch) step=$($a.Step) loss=$($a.Loss)"
Write-Output "after  $($b.Time.ToString('HH:mm:ss')) epoch=$($b.Epoch) step=$($b.Step) loss=$($b.Loss)"
$elapsed = ($b.Time - $a.Time).TotalSeconds
if ($WaitSeconds -gt 0 -and $b.Step -gt $a.Step) {
    $rate = ($b.Step - $a.Step) / $elapsed
    $remaining = (79335 - $b.Step) / $rate
    Write-Output (
        "delta_steps=$($b.Step-$a.Step) elapsed_s=$([math]::Round($elapsed)) " +
        "rate=$([math]::Round($rate,2))/s remaining_hours=$([math]::Round($remaining/3600,2))"
    )
}
Write-Output "checkpoints=$($b.Checkpoints)"
Write-Output "gpu=$($b.Gpu)"
Write-Output "last_epoch_mean=$($b.EpochMeans | Select-Object -Last 1)"
