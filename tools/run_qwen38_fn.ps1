[CmdletBinding()]
param(
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16'),
    [string]$NgramPath,
    [string]$Executable,
    [string]$ModelId,
    [ValidateRange(1,65535)][int]$Port,
    [ValidateSet('dflash2','mtp')][string]$Backend,
    [string]$DraftPath
)
$launchOptions = @{} + $PSBoundParameters
$launchOptions.ModelDirectory = $ModelDirectory
& (Join-Path $PSScriptRoot 'invoke_qwen_server.ps1') -Profile flash-next @launchOptions
