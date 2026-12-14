[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('qwen4','flash-next')][string]$Profile,
    [string]$Executable = (Join-Path $PSScriptRoot '../build-win-arm64/apps/infernix-serve.exe'),
    [Parameter(Mandatory)][string]$ModelDirectory,
    [string]$NgramPath,
    [string]$ModelId = 'infernix-fastq',
    [ValidateRange(1,65535)][int]$Port = 18002,
    [ValidateSet('plain','mtp','dflash2')][string]$Backend,
    [ValidateSet('none','minimal','low','medium','high','xhigh','max')][string]$ReasoningEffort = 'xhigh',
    [switch]$LoopCD,
    [switch]$ExpertA16,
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

function Get-MissingModelFiles {
    param([string]$Directory, [string[]]$Files)
    $Files | Where-Object { !(Test-Path -LiteralPath (Join-Path $Directory $_) -PathType Leaf) }
}

function Install-HubModelFiles {
    param([string]$Repository, [string]$Revision, [string]$Directory, [string[]]$Files)

    $missing = @(Get-MissingModelFiles -Directory $Directory -Files $Files)
    if (!$missing.Count) { return }

    $hf = Get-Command hf -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$hf) {
        throw "Missing model files in '$Directory'. Install the Hugging Face CLI (hf) and add it to PATH to download them."
    }
    Write-Host "Downloading $($missing -join ', ') to '$Directory'."
    & $hf.Source download $Repository @missing --revision $Revision --local-dir $Directory
    if ($LASTEXITCODE -ne 0) {
        throw "Hugging Face download for '$Repository' exited with code $LASTEXITCODE."
    }
    $missing = @(Get-MissingModelFiles -Directory $Directory -Files $missing)
    if ($missing.Count) {
        throw "Download for '$Repository' left missing files in '$Directory': $($missing -join ', ')."
    }
}

if (!$Backend) { $Backend = 'dflash2' }
$flashNext = $Profile -eq 'flash-next'
if ($LoopCD) {
    if ($flashNext -or ($PSBoundParameters.ContainsKey('LoopPasses') -and $LoopPasses -ne 3)) {
        throw '-LoopCD requires Qwen4 v2.2 with three passes.'
    }
    if (!$LoopAdapter) {
        $LoopAdapter = Join-Path $HOME 'models/Looped-Qwen4-35B-A3B/v2.2/Qwen4-35B-A3B-v2.2-loop.infernix'
    }
}
if ($flashNext) {
    $modelFile = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix'
    $ngramFile = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram'
    if ($NgramPath -and !(Test-Path -LiteralPath $NgramPath -PathType Leaf)) {
        throw "N-gram volume missing at '$NgramPath'. Omit -NgramPath to download the default volume."
    }
    if ($Backend -eq 'dflash2' -and $PSBoundParameters.ContainsKey('DraftPath') -and
        !(Test-Path -LiteralPath $DraftPath -PathType Leaf)) {
        throw "DFlash2 companion missing at '$DraftPath'. Use a converted .infernix companion or omit -DraftPath to download one."
    }
    $modelFiles = @($modelFile, "$modelFile.part-0001", "$modelFile.part-0002")
    if (!$NgramPath) { $modelFiles += $ngramFile }
    Install-HubModelFiles -Repository 'eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ' `
        -Revision '3369c4725abb383a92cb9495882f442c8a27b20f' -Directory $ModelDirectory -Files $modelFiles
    if ($Backend -eq 'dflash2' -and !$PSBoundParameters.ContainsKey('DraftPath')) {
        $draftFile = 'Qwen3.8-Flash-Next-DFlash2-Infernix.infernix'
        $DraftPath = Join-Path $ModelDirectory $draftFile
        if (!(Test-Path -LiteralPath $DraftPath -PathType Leaf)) {
            $installedDraft = Join-Path $HOME "models/Qwen3.8-Flash-Next-DFlash2-Infernix/$draftFile"
            if (Test-Path -LiteralPath $installedDraft -PathType Leaf) {
                $DraftPath = $installedDraft
            } else {
                Install-HubModelFiles -Repository 'wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix' `
                    -Revision '9f450f303e07e087a8db1d56718e8f0e591701ba' -Directory $ModelDirectory -Files $draftFile
            }
        }
    }
    $template = (Get-Item -LiteralPath (Join-Path $PSScriptRoot 'chat_templates/qwen3_8.jinja')).FullName
    $profileOptions = @('--chat-template', $template, '--vision', '--kv-dtype', 'k8v4', '--fast-path', 'preemption',
        '--host-context-mib', '256', '--max-concurrency', '4', '--reasoning-effort', 'medium', '--ram-free-mib', '2048')
} else {
    $modelFile = 'Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix'
    $ngramFile = 'Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram'
    $profileOptions = @('--vision', '--kv-dtype', 'int8', '--host-context-mib', '4096', '--max-concurrency', '8',
        '--reasoning-effort', $ReasoningEffort.ToLowerInvariant(), '--temperature', '1', '--top-p', '0.95', '--top-k', '20', '--min-p', '0')
}
$modelPath = Join-Path $ModelDirectory $modelFile
if (!(Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Model artifact missing at '$modelPath'. Place the artifact and any shards there or pass -ModelDirectory with their location."
}
if (!$NgramPath) { $NgramPath = Join-Path $ModelDirectory $ngramFile }
if (!(Test-Path -LiteralPath $NgramPath -PathType Leaf)) {
    $hint = if ($flashNext) { ' or pass -NgramPath with its location' } else { '' }
    throw "N-gram volume missing at '$NgramPath'. Place the volume alongside the artifact$hint."
}
$model = (Get-Item -LiteralPath $modelPath).FullName
$ngram = (Get-Item -LiteralPath $NgramPath).FullName
$options = @(
    $model, '--model-id', $ModelId,
    '--ngram-volume', $ngram, '--ngram-residency', 'volume', '--ngram-cache-mib', '256',
    '--max-context', '262144', '--kv-capacity', $(if ($flashNext) { '524288' } else { '1048576' }), '--prefill-chunk', '16384',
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
if ($LoopCD) { $options += '--loop-cd' }
if ($LoopAdapter) {
    $options += @('--loop-adapter', (Get-Item -LiteralPath $LoopAdapter).FullName)
    if ($LoopCD) { $options += @('--loop-passes', '3') }
    elseif ($PSBoundParameters.ContainsKey('LoopPasses')) { $options += @('--loop-passes', $LoopPasses) }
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
# The reproducible route uses the artifacts' A16 expert inputs.
if ($Reproducible) { $options += '--reproducible' } elseif (!$ExpertA16) { $options += '--expert-a4-activations' }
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
    if ($server.ExitCode) { throw "Infernix server exited with code $($server.ExitCode)." }
} finally {
    if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() }
    $server.Dispose()
}
