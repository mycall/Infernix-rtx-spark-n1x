[CmdletBinding()]
param(
    [string]$Executable = (Join-Path $PSScriptRoot '../build-win-arm64/apps/infernix-serve.exe'),
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16'),
    [string]$ModelId = 'infernix-fastq',
    [ValidateRange(1,65535)][int]$Port = 18002
)
$ErrorActionPreference = 'Stop'
$stem = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix'
$model = (Get-Item -LiteralPath (Join-Path $ModelDirectory "$stem-FastQ-RHT16.infernix")).FullName
$ngram = (Get-Item -LiteralPath (Join-Path $ModelDirectory "$stem.ngram")).FullName
$template = (Get-Item -LiteralPath (Join-Path $PSScriptRoot 'chat_templates/qwen3_8.jinja')).FullName
$options = @(
    $model, '--model-id', $ModelId, '--chat-template', $template,
    '--expert-a4-activations', '--spec', 'mtp', '--draft-tokens', 'auto', '--lm-head-draft',
    '--ngram-volume', $ngram, '--ngram-residency', 'volume', '--ngram-cache-mib', '256',
    '--ngram-draft-tokens', '31', '--ngram-min-match', '8', '--kv-dtype', 'k8v4',
    '--max-context', '262144', '--kv-capacity', '524288', '--fast-path', 'preemption',
    '--host-context-mib', '256', '--max-concurrency', '4', '--prefill-chunk', '16384',
    '--pending-timeout-ms', '300000', '--preserve-thinking', '--restore-tool-reasoning',
    '--reasoning-effort', 'medium', '--reasoning-loop', 'conclude', '--tolerant-tool-calls',
    '--default-max-tokens', '32768', '--ram-free-mib', '2048', '--host', '127.0.0.1', '--port', $Port
)
$launch = [Diagnostics.ProcessStartInfo]::new((Get-Item -LiteralPath $Executable).FullName)
$launch.UseShellExecute = $false
$launch.Environment['INFERNIX_EXPERTS_ON_GPU'] = '1'
$launch.Environment['INFERNIX_DRAFT_EXPERT_PRUNE'] = '0.10'
foreach ($option in $options) { $launch.ArgumentList.Add([string]$option) }
$server = [Diagnostics.Process]::Start($launch)
try {
    $server.WaitForExit()
    if ($server.ExitCode) { throw "FastQ server exited with code $($server.ExitCode)." }
} finally {
    if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() }
    $server.Dispose()
}
