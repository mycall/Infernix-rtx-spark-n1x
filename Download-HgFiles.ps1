#requires -Version 7.2
<#
.SYNOPSIS
Downloads the complete FastQ-RHT16 Hugging Face snapshot used by the TadayukiOkada fork.
.EXAMPLE
.\Download-HgFiles.ps1 -DryRun
.EXAMPLE
.\Download-HgFiles.ps1
#>
[CmdletBinding()]
param(
    [string]$ModelsDirectory = (Join-Path $HOME 'models'),
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = 'eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ'
$revision = '3369c4725abb383a92cb9495882f442c8a27b20f'
$stem = 'Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix'
$destination = Join-Path $ModelsDirectory "$stem-FastQ-RHT16"
$ngram = "$stem.ngram"
$source = Join-Path $ModelsDirectory "$stem-HC4-W4Dense/$ngram"
$target = Join-Path $destination $ngram
$template = Join-Path $destination 'qwen3_8.jinja'
$templateUrl = 'https://raw.githubusercontent.com/TadayukiOkada/Infernix-dgx-spark-gb10/d29fe4492cd1b965c4590dfb5a92e459dc215c87/tools/chat_templates/qwen3_8.jinja'
$templateHash = '5B335362C5E725DC3D17B1FEAE93F0593D50C49E57712566D6C5A659F01F6975'
$hf = Get-Command hf -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (!$hf) { throw 'This downloader requires the Hugging Face CLI (hf). Install it with: uv tool install huggingface_hub' }
$options = @('download', $repo, '--revision', $revision, '--local-dir', $destination)
if ($DryRun) {
    Write-Host "Also includes the fork's chat template at $template"
    $options += '--dry-run'
} elseif (!(Test-Path -LiteralPath $template -PathType Leaf) -or
    (Get-FileHash -LiteralPath $template).Hash -ne $templateHash) {
    [void][IO.Directory]::CreateDirectory($destination)
    $partial = "$template.$([guid]::NewGuid()).tmp"
    try {
        Invoke-WebRequest -Uri $templateUrl -OutFile $partial
        if ((Get-FileHash -LiteralPath $partial).Hash -ne $templateHash) { throw 'Unexpected chat template checksum.' }
        [IO.File]::Move($partial, $template, $true)
    } finally { [IO.File]::Delete($partial) }
}
if (!$DryRun -and !(Test-Path -LiteralPath $target) -and (Test-Path -LiteralPath $source -PathType Leaf)) {
    # The pinned snapshot and the published HC4 artifact share this LFS object.
    $sha256 = '7545c15eb5db85e8ec8cec79777fdf68083b5321ce2046dd4e149fd75c81b366'
    if ((Get-Item -LiteralPath $source).Length -eq 29127258112 -and
        (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -eq $sha256) {
        [void][IO.Directory]::CreateDirectory($destination)
        try {
            New-Item -ItemType HardLink -Path $target -Target $source -ErrorAction Stop | Out-Null
            Write-Host "Reusing the verified HC4 n-gram at $target"
            $options += @('--exclude', $ngram)
        } catch {
            Write-Verbose "Could not hard-link the n-gram. The Hub client will fetch or verify it. $_"
        }
    }
}
& $hf.Source @options
if ($LASTEXITCODE) { throw "Hugging Face download exited with code $LASTEXITCODE. Rerun the script to continue." }
