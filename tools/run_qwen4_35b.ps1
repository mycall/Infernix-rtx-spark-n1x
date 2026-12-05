[CmdletBinding()]
param(
    [string]$Executable = (Join-Path $PSScriptRoot '../build-win-arm64/apps/infernix-serve.exe'),
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix'),
    [string]$ModelId = 'infernix-fastq',
    [ValidateRange(1,65535)][int]$Port = 18002,
    [ValidateSet('dflash2','mtp')][string]$Backend,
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
    $model, '--model-id', $ModelId, '--spec', $Backend,
    '--expert-a4-activations', '--draft-tokens', 'auto', '--lm-head-draft',
    '--ngram-volume', $ngram, '--ngram-residency', 'volume', '--ngram-cache-mib', '256',
    '--ngram-draft-tokens', '31', '--ngram-min-match', '8',
    '--max-context', '262144', '--kv-capacity', '524288', '--prefill-chunk', '16384',
    '--pending-timeout-ms', '300000', '--preserve-thinking', '--restore-tool-reasoning',
    '--reasoning-loop', 'conclude', '--tolerant-tool-calls',
    '--default-max-tokens', '32768', '--host', '127.0.0.1', '--port', $Port
) + $profileOptions
if ($Backend -eq 'dflash2') {
    $options += @('--draft-model', (Get-Item -LiteralPath $DraftPath).FullName)
}
$launch = [Diagnostics.ProcessStartInfo]::new((Get-Item -LiteralPath $Executable).FullName)
$launch.UseShellExecute = $false
$launch.Environment['INFERNIX_EXPERTS_ON_GPU'] = '1'
$launch.Environment['INFERNIX_DRAFT_EXPERT_PRUNE'] = '0.10'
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
