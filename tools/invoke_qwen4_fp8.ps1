# Invoked by run_qwen4_35b.ps1. Only launch sets produced by build_qwen4_fp8.ps1.
#Requires -Version 7.2
[CmdletBinding()]
param(
    [string]$Executable = (Join-Path $PSScriptRoot '../build-win-arm64-fp8/apps/infernix-serve.exe'),
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen4-35B-A3B-FP8-N1X'),
    [string]$ModelId = 'qwen4-35b-fp8',
    [int]$Port = 18012,
    [string]$Backend = 'plain',
    [string]$Table = 'FP8',
    [string]$Residency = 'volume',
    [int]$Context = 32768,
    [int]$Pool = $Context,
    [int]$Lanes = 1,
    [string]$ReasoningEffort = 'high',
    [int]$NgramDraftTokens = 0,
    [string]$DraftPath,
    [switch]$Lossless,
    [switch]$Reproducible,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($ReasoningEffort -notin 'low','high','xhigh') { throw 'FP8 supports low, high and xhigh reasoning.' }
if ($Port -eq 18002) { throw 'Port 18002 is reserved for the FastQ launcher.' }
if ($Pool -lt $Context) { throw 'The KV pool must cover the request context.' }
if ($Backend -ne 'dflash2' -and $DraftPath) { throw '-DraftPath requires -Backend dflash2.' }
if ($Backend -eq 'plain' -and $NgramDraftTokens) { throw 'Plain decoding requires zero n-gram draft tokens.' }
if ($Lossless -and ($Backend -ne 'plain' -or $Reproducible)) { throw 'Use -Lossless alone with plain decoding.' }
if (!$PSBoundParameters.ContainsKey('ModelId') -and $Table -ne 'FP8') { $ModelId += "-$Table" }
$manifest = Get-Content -LiteralPath (Join-Path $ModelDirectory 'manifest.json') -Raw | ConvertFrom-Json -AsHashtable
if ($manifest.profile -cne 'Qwen4-35B-A3B-FP8-N1X' -or
    $manifest.sources.target.revision -cne '96ea0a8503cae69ab63ba4710bce595e50d2998e') {
    throw 'Expected the pinned official FP8 conversion manifest.'
}
function Resolve-ProfileFile($Record, [int]$Offset, [string]$Identity, [string]$Override) {
    $name = $Record.file
    if (!$name -or [IO.Path]::GetFileName($name) -cne $name) { throw "Invalid manifest filename '$name'." }
    $path = if ($Override) { $Override } else { Join-Path $ModelDirectory $name }
    $file = Get-Item -LiteralPath $path
    if ($file.Length -ne $Record.bytes) { throw "Size mismatch for $name." }
    $stream = $file.OpenRead()
    try {
        $stream.Position = $Offset
        $id = [byte[]]::new(16)
        if ($stream.Read($id, 0, 16) -ne 16 -or [Convert]::ToHexString($id) -ne $Identity) {
            throw "Identity mismatch for $name."
        }
        $stream.Position = 0
        if ([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream)) -ne $Record.sha256) {
            throw "SHA256 mismatch for $name."
        }
    } finally { $stream.Dispose() }
    return $file.FullName
}

$target = $manifest.target
if (!$target.parts.Count) { throw 'No FP8 artifact parts.' }
$parts = @(foreach ($part in $target.parts) { Resolve-ProfileFile $part 16 $target.id })
$volume = $manifest.tables[$Table.ToUpperInvariant()]
if (!$volume) { throw "No verified $Table table in this conversion." }
if ($Table -ne 'FP8' -and $manifest.sources.bf16.revision -cne 'c93e56b88723044caa5fb44d752795e41f7a0cc8') {
    throw 'Expected the verified official BF16 table source.'
}
$ngram = Resolve-ProfileFile $volume 44 $volume.id
$options = @(
    $parts[0], '--model-id', $ModelId, '--host', '127.0.0.1', '--port', $Port,
    '--ngram-volume', $ngram, '--ngram-residency', $Residency.ToLowerInvariant(),
    '--max-context', $Context, '--kv-capacity', $Pool, '--max-concurrency', $Lanes,
    '--kv-dtype', 'bf16', '--expert-state', 'off', '--host-context-mib', '256',
    '--reasoning-effort', $ReasoningEffort.ToLowerInvariant(), '--preserve-thinking', '--restore-tool-reasoning',
    '--reasoning-loop', 'off', '--no-thinking-answer-room', '--vision', '--tolerant-tool-calls',
    '--temperature', '1', '--top-p', '0.95', '--top-k', '20', '--min-p', '0',
    '--ngram-draft-tokens', $NgramDraftTokens
)
if ($Lossless) { $options += '--lossless' }
if ($Reproducible) { $options += '--reproducible' }
if ($Backend -ne 'plain') {
    $options += @('--spec', $Backend.ToLowerInvariant(), '--draft-tokens', 'auto')
    if ($Backend -eq 'dflash2') {
        $draft = $manifest.dflash2
        if (!$draft -or $draft.parts.Count -ne 1) { throw 'Missing verified DFlash2 companion.' }
        $options += @('--draft-model', (Resolve-ProfileFile $draft.parts[0] 16 $draft.id $DraftPath))
    }
}
$launch = [Diagnostics.ProcessStartInfo]::new((Get-Item -LiteralPath $Executable).FullName)
$launch.UseShellExecute = $false
$launch.Environment['INFERNIX_EXPERTS_ON_GPU'] = '1'
$launch.Environment['INFERNIX_DRAFT_EXPERT_PRUNE'] = '0'
$launch.Environment['INFERNIX_TMP_NGRAM_PARALLEL_GATHER'] = '1'
foreach ($option in $options) { $launch.ArgumentList.Add([string]$option) }
$plan = [ordered]@{
    executable = $launch.FileName
    arguments = $launch.ArgumentList
    artifact = $target.id
    table = $Table
    volume = $volume.id
    backend = $Backend
    draftPrune = $launch.Environment['INFERNIX_DRAFT_EXPERT_PRUNE']
}
if ($DryRun) { $plan | ConvertTo-Json -Depth 4; return }
if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
    throw "Port $Port is already in use. Select a separate -Port."
}
Write-Host ($plan | ConvertTo-Json -Depth 4 -Compress)
$server = [Diagnostics.Process]::Start($launch)
try {
    $server.WaitForExit()
    if ($server.ExitCode) { throw "FP8 server exited with code $($server.ExitCode)." }
} finally {
    if (!$server.HasExited) { $server.Kill(); $server.WaitForExit() }
    $server.Dispose()
}
