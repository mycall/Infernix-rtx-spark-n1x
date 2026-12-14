[CmdletBinding()]
param(
    [string]$Executable,
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix'),
    [string]$ModelId,
    [ValidateRange(1,65535)][int]$Port,
    [ValidateSet('plain','mtp','dflash2')][string]$Backend,
    [ValidateSet('none','minimal','low','medium','high','xhigh','max')][string]$ReasoningEffort = 'xhigh',
    [switch]$LoopCD,
    [switch]$ExpertA16,
    [string]$LoopAdapter,
    [ValidateRange(1,3)][int]$LoopPasses,
    [ValidateSet('off','stop','conclude')][string]$ReasoningLoop,
    [ValidateRange(1,2147483647)][int]$DefaultThinkingBudget,
    [switch]$NoThinkingAnswerRoom,
    [ValidateRange(0,63)][int]$NgramDraftTokens,
    [switch]$Reproducible,
    [string]$DraftPath
)
$launchOptions = @{} + $PSBoundParameters
$launchOptions.ModelDirectory = $ModelDirectory
& (Join-Path $PSScriptRoot 'invoke_qwen_server.ps1') -Profile qwen4 @launchOptions
