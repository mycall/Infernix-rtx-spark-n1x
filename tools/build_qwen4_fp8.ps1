#Requires -Version 7.2
[CmdletBinding()]
param(
    [string]$Python = (Join-Path $env:LOCALAPPDATA 'infernix-native-deps/convert311/Scripts/python.exe'),
    [string]$Target = (Join-Path $HOME 'models/Qwen4-35B-A3B-FP8'),
    [string]$Out = (Join-Path $HOME 'models/Qwen4-35B-A3B-FP8-N1X'),
    [string]$Draft,
    [string]$BF16,
    [ValidateRange(1,8)][int]$Workers = 2,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$cli = @('-X', 'utf8', '-m', 'tools.flash_next.qwen4_35b', '--target', [IO.Path]::GetFullPath($Target),
         '--out', [IO.Path]::GetFullPath($Out), '--workers', $Workers)
if ($Draft) { $cli += @('--draft', [IO.Path]::GetFullPath($Draft)) }
if ($BF16) { $cli += @('--bf16', [IO.Path]::GetFullPath($BF16)) }
if ($DryRun) { $cli += '--dry-run' }
Push-Location (Join-Path $PSScriptRoot '..')
try {
    & $Python @cli
    if ($LASTEXITCODE) { throw "Qwen4 preparation failed with exit code $LASTEXITCODE." }
} finally { Pop-Location }
