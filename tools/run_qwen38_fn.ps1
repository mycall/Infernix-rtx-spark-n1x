[CmdletBinding()]
param(
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16'),
    [string]$Executable,
    [string]$ModelId,
    [ValidateRange(1,65535)][int]$Port,
    [ValidateSet('dflash2','mtp')][string]$Backend,
    [string]$DraftPath
)
$launchOptions = @{} + $PSBoundParameters
$launchOptions.ModelDirectory = $ModelDirectory
& (Join-Path $PSScriptRoot 'run_qwen4_35b.ps1') @launchOptions
