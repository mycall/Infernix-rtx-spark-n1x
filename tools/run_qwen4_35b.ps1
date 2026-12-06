[CmdletBinding()]
param(
    [string]$Executable = (Join-Path $PSScriptRoot '../build-win-arm64/apps/infernix-serve.exe'),
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix'),
    [string]$ModelId = 'infernix-fastq',
    [ValidateRange(1,65535)][int]$Port = 18002,
    [ValidateSet('plain','mtp','dflash2')][string]$Backend,
    [string]$LoopAdapter,
    [ValidateRange(1,3)][int]$LoopPasses,
    [ValidateSet('off','stop','conclude')][string]$ReasoningLoop = 'conclude',
    [ValidateRange(1,2147483647)][int]$DefaultThinkingBudget,
    [switch]$NoThinkingAnswerRoom,
    [ValidateRange(0,63)][int]$NgramDraftTokens = 31,
    [switch]$Reproducible,
    [string]$DraftPath = (Join-Path $HOME 'models/Qwen4-35B-A3B-DFlash2-Infernix/Qwen4-35B-A3B-DFlash2-Infernix.infernix')
)
$ErrorActionPreference = 'Stop'
$qwen4File = 'Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix'
$flashNextFile = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix'
$flashNext = !(Test-Path -LiteralPath (Join-Path $ModelDirectory $qwen4File)) -and
    (Test-Path -LiteralPath (Join-Path $ModelDirectory $flashNextFile))
if ($flashNext) {
    $modelFile = $flashNextFile
    $ngramFile = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram'
    if (!$Backend) { $Backend = 'mtp' }
    if ($Backend -eq 'dflash2' -and !$PSBoundParameters.ContainsKey('DraftPath')) {
        throw 'Supply -DraftPath for a Flash-Next DFlash2 companion.'
    }
    $template = (Get-Item -LiteralPath (Join-Path $PSScriptRoot 'chat_templates/qwen3_8.jinja')).FullName
    $profileOptions = @('--chat-template', $template, '--kv-dtype', 'k8v4', '--fast-path', 'preemption',
        '--host-context-mib', '256', '--max-concurrency', '4', '--reasoning-effort', 'medium', '--ram-free-mib', '2048')
} else {
    $modelFile = $qwen4File
    $ngramFile = 'Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram'
    if (!$Backend) { $Backend = 'dflash2' }
    $profileOptions = @('--vision', '--kv-dtype', 'int8', '--host-context-mib', '4096', '--max-concurrency', '8',
        '--reasoning-effort', 'xhigh', '--temperature', '1', '--top-p', '0.95', '--top-k', '20', '--min-p', '0')
}
$model = (Get-Item -LiteralPath (Join-Path $ModelDirectory $modelFile)).FullName
$ngram = (Get-Item -LiteralPath (Join-Path $ModelDirectory $ngramFile)).FullName
$options = @(
    $model, '--model-id', $ModelId,
    '--ngram-volume', $ngram, '--ngram-residency', 'volume', '--ngram-cache-mib', '256',
    '--max-context', '262144', '--kv-capacity', '524288', '--prefill-chunk', '16384',
    '--pending-timeout-ms', '300000', '--preserve-thinking', '--restore-tool-reasoning',
    '--reasoning-loop', $ReasoningLoop.ToLowerInvariant(), '--tolerant-tool-calls',
    '--default-max-tokens', '32768', '--host', '127.0.0.1', '--port', $Port
) + $profileOptions
if ($PSBoundParameters.ContainsKey('DefaultThinkingBudget')) {
    $options += @('--default-thinking-budget', $DefaultThinkingBudget)
}
if ($NoThinkingAnswerRoom) { $options += '--no-thinking-answer-room' }
if ($LoopPasses -gt 1 -and !$LoopAdapter) {
    if ($flashNext) { throw 'Supply a compatible -LoopAdapter for the selected model.' }
    $LoopAdapter = Join-Path $HOME 'models/Looped-Qwen4-35B-A3B/Qwen4-35B-A3B-step40-loop.infernix'
}
if ($LoopAdapter) {
    $options += @('--loop-adapter', (Get-Item -LiteralPath $LoopAdapter).FullName)
    if ($PSBoundParameters.ContainsKey('LoopPasses')) { $options += @('--loop-passes', $LoopPasses) }
}
if ($Backend -eq 'plain') {
    if ($PSBoundParameters.ContainsKey('NgramDraftTokens') -and $NgramDraftTokens -ne 0) {
        throw 'Plain decoding requires -NgramDraftTokens 0.'
    }
    $options += @('--ngram-draft-tokens', '0')
} else {
    $options += @('--spec', $Backend, '--draft-tokens', 'auto', '--lm-head-draft',
        '--ngram-draft-tokens', $NgramDraftTokens, '--ngram-min-match', '8')
}
# The A3B narrow W4A4 kernel is a fast path. Its deterministic route uses the artifact's A16 expert inputs.
if ($Reproducible) { $options += '--reproducible' } else { $options += '--expert-a4-activations' }
if ($Backend -eq 'dflash2') {
    $options += @('--draft-model', (Get-Item -LiteralPath $DraftPath).FullName)
}
$launch = [Diagnostics.ProcessStartInfo]::new((Get-Item -LiteralPath $Executable).FullName)
$launch.UseShellExecute = $false
$launch.Environment['INFERNIX_EXPERTS_ON_GPU'] = '1'
$launch.Environment['INFERNIX_DRAFT_EXPERT_PRUNE'] = if ($Reproducible) { '0' } else { '0.10' }
if (!$flashNext) { $launch.Environment['INFERNIX_TMP_NGRAM_PARALLEL_GATHER'] = '1' }
foreach ($option in $options) { $launch.ArgumentList.Add([string]$option) }
$server = [Diagnostics.Process]::Start($launch)
try {
    $server.WaitForExit()
    if ($server.ExitCode) { throw "FastQ server exited with code $($server.ExitCode)." }
} finally {
    if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() }
    $server.Dispose()
}
