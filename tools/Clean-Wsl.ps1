#requires -Version 7.2
<#
.SYNOPSIS
Removes the default persistent WSLC containers, n-gram volumes and image for Infernix on N1X.
.DESCRIPTION
Uses the active WSLC session. Removing a serving container stops its endpoint.
The named volumes contain staged copies of the n-grams. Host model files are outside the cleanup scope.
.EXAMPLE
.\tools\Clean-Wsl.ps1 -WhatIf
.EXAMPLE
.\tools\Clean-Wsl.ps1
#>
[CmdletBinding(SupportsShouldProcess)]
param()

$ErrorActionPreference = 'Stop'
function Invoke-Wslc([string[]]$Arguments) {
    & wslc @Arguments
    if ($LASTEXITCODE) { throw "wslc $($Arguments -join ' ') exited with code $LASTEXITCODE." }
}

$containers = Invoke-Wslc @('ps', '-a', '--no-trunc', '--format', 'json') |
    ForEach-Object { $_ | ConvertFrom-Json }
$volumes = Invoke-Wslc @('volume', 'ls', '-q')
$images = Invoke-Wslc @('images', '--format', 'json') | ForEach-Object { $_ | ConvertFrom-Json }

foreach ($container in $containers) {
    if ($container.Names -cin @('infernix-n1x-fastq-mtp', 'infernix-n1x-hc4-256k') -and
        $PSCmdlet.ShouldProcess($container.Names, 'Stop and remove WSLC container')) {
        Invoke-Wslc @('rm', '--force', $container.ID)
    }
}
foreach ($volume in $volumes) {
    if ($volume -cin @('infernix-fastq-ple', 'infernix-hc4-ple-a78ba00a') -and
        $PSCmdlet.ShouldProcess($volume, 'Remove WSLC n-gram volume')) {
        Invoke-Wslc @('volume', 'rm', $volume)
    }
}
foreach ($image in $images) {
    $tag = "$($image.Repository):$($image.Tag)"
    if ($tag -ceq 'infernix:n1x' -and $PSCmdlet.ShouldProcess($tag, 'Remove WSLC image tag')) {
        Invoke-Wslc @('image', 'rm', '--no-prune', $tag)
    }
}
