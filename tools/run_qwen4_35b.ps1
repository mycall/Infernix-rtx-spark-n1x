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
    [string]$DraftPath,
    [ValidateSet('FastQ','FP8')][string]$Variant = 'FastQ',
    [ValidateSet('FP8','BF16','P12')][string]$Table,
    [ValidateSet('volume','ram')][string]$Residency,
    [ValidateRange(512,262144)][int]$Context,
    [ValidateRange(512,1048576)][int]$Pool,
    [ValidateRange(1,8)][int]$Lanes,
    [switch]$Lossless,
    [switch]$DryRun
)
$launchOptions = @{} + $PSBoundParameters
$launchOptions.Remove('Variant')
if ($Variant -eq 'FP8') {
    foreach ($key in 'LoopCD','LoopAdapter','LoopPasses','ReasoningLoop','DefaultThinkingBudget','ExpertA16','NoThinkingAnswerRoom') {
        if ($launchOptions.ContainsKey($key)) { throw "-$key is not an FP8 profile option." }
    }
    & (Join-Path $PSScriptRoot 'invoke_qwen4_fp8.ps1') @launchOptions
    return
}
foreach ($key in 'Table','Residency','Context','Pool','Lanes','Lossless','DryRun') {
    if ($launchOptions.ContainsKey($key)) { throw "-$key requires -Variant FP8." }
}
$launchOptions.ModelDirectory = $ModelDirectory
& (Join-Path $PSScriptRoot 'invoke_qwen_server.ps1') -Profile qwen4 @launchOptions
