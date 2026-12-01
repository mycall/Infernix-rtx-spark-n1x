[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ModelPath,
    [string]$NgramVolume = 'infernix-fastq-ple',
    [string]$Image = 'infernix:n1x',
    [string]$Name = 'infernix-n1x-fastq-mtp',
    [ValidateRange(1, 65535)][int]$Port = 8001,
    [ValidateRange(1, 2147483647)][int]$KvCapacity = 1048576,
    [switch]$ExactDraftExperts,
    [switch]$PrintOnly
)

$ErrorActionPreference = 'Stop'
$weights = Get-Item -LiteralPath $ModelPath
if ($weights.PSIsContainer -or $weights.Extension -ne '.infernix') { throw 'Supply the FastQ-RHT16 .infernix file.' }
$template = Get-Item -LiteralPath "$PSScriptRoot/chat_templates/qwen3_8.jinja"
$draftPrune = if ($ExactDraftExperts) { '0.0' } else { '0.10' }
$arguments = @(
    'run', '-d', '--name', $Name, '--gpus', 'all', '--pull', 'never',
    '--env', 'INFERNIX_EXPERTS_ON_GPU=1',
    '--env', "INFERNIX_DRAFT_EXPERT_PRUNE=$draftPrune",
    '--mount', "type=bind,source=$($weights.DirectoryName),target=/model,readonly",
    '--mount', "type=bind,source=$($template.DirectoryName),target=/templates,readonly",
    '--mount', "type=volume,source=$NgramVolume,target=/ple,readonly",
    '-p', "127.0.0.1:${Port}:8002",
    $Image, 'infernix-serve', "/model/$($weights.Name)", '--model-id', 'infernix-fastq',
    '--chat-template', "/templates/$($template.Name)", '--expert-a4-activations',
    '--spec', 'mtp', '--draft-tokens', 'auto', '--lm-head-draft',
    '--ngram-volume', '/ple/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram',
    '--ngram-residency', 'volume', '--ngram-cache-mib', '4096',
    '--ngram-draft-tokens', '31', '--ngram-min-match', '8',
    '--kv-dtype', 'int8', '--max-context', '262144', '--kv-capacity', [string]$KvCapacity,
    '--fast-path', 'preemption', '--host-context-mib', '4096',
    '--max-concurrency', '8', '--prefill-chunk', '12288', '--pending-timeout-ms', '300000',
    '--preserve-thinking', '--restore-tool-reasoning', '--reasoning-effort', 'medium',
    '--reasoning-loop', 'conclude', '--tolerant-tool-calls',
    '--default-max-tokens', '32768', '--host', '0.0.0.0', '--port', '8002'
)
if ($PrintOnly) { $arguments | ConvertTo-Json; return }
& wslc volume inspect $NgramVolume | Out-Null
if ($LASTEXITCODE) { throw "Could not open WSLC n-gram volume '$NgramVolume'." }
& wslc @arguments
if ($LASTEXITCODE) { throw "Could not start WSLC container '$Name'." }
