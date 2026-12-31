#Requires -Version 7.2
# Own a single local server for the entire run. Never attach to a pre-existing port.
[CmdletBinding()]
param(
    [ValidateSet('FastQ','FP8')][string]$Variant = 'FP8',
    [ValidateSet('FP8','P12','BF16')][string]$Table,
    [ValidateSet('plain','mtp','dflash2')][string]$Backend,
    [int]$Port = 18013,
    [int]$Context = 32768,
    [int]$Pool = $Context,
    [int]$Lanes = 1,
    [string]$ModelDirectory,
    [string]$Executable = (Join-Path $PSScriptRoot '../../build-win-arm64-fp8/apps/infernix-serve.exe'),
    [switch]$Reproducible,
    [switch]$Measure,
    [switch]$CollectCodingAnswers,
    [switch]$CollectSanity,
    [switch]$CollectMiss,
    [switch]$LoopCD,
    [string]$LoopAdapter,
    [ValidateSet('pilot','held-out')][string]$Quality,
    [string]$Python = (Join-Path $env:LOCALAPPDATA 'infernix-native-deps/convert311/Scripts/python.exe'),
    [Parameter(Mandatory)][string]$OutDir
)
$ErrorActionPreference = 'Stop'
if ($Port -eq 18002 -or [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
    throw "Choose an unused test port. Port $Port is unavailable."
}
if ($Variant -eq 'FastQ' -and ($Table -or $PSBoundParameters.ContainsKey('Context') -or
    $PSBoundParameters.ContainsKey('Pool') -or $PSBoundParameters.ContainsKey('Lanes'))) {
    throw 'FastQ retains its own table, context, pool and lanes.'
}
$out = (New-Item -ItemType Directory -Path $OutDir).FullName
$root = "http://127.0.0.1:$Port"
$model = if ($Variant -eq 'FastQ') { 'infernix-fastq' } elseif (!$Table -or $Table -eq 'FP8') {
    'qwen4-35b-fp8'
} else { "qwen4-35b-fp8-$Table" }
$info = [Diagnostics.ProcessStartInfo]::new((Get-Process -Id $PID).Path)
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
$parameters = @('-NoProfile','-File',"$PSScriptRoot/../../tools/run_qwen4_35b.ps1",
    '-Variant',$Variant,'-Port',$Port,'-Executable',$Executable)
if ($Variant -eq 'FP8') { $parameters += @('-Context',$Context,'-Pool',$Pool,'-Lanes',$Lanes) }
if ($Table) { $parameters += @('-Table',$Table) }
if ($Backend) { $parameters += @('-Backend',$Backend) }
if ($LoopCD) { $parameters += '-LoopCD' }
if ($LoopAdapter) { $parameters += @('-LoopAdapter',$LoopAdapter,'-LoopPasses','3') }
if ($Variant -eq 'FastQ' -and $Backend -eq 'plain') {
    $parameters += @('-ReasoningEffort','high','-ExpertA16','-ReasoningLoop','off','-NoThinkingAnswerRoom')
}
if ($ModelDirectory) { $parameters += @('-ModelDirectory',$ModelDirectory) }
if ($Reproducible) { $parameters += '-Reproducible' }
foreach ($param in $parameters) { $info.ArgumentList.Add([string]$param) }
$process = [Diagnostics.Process]::Start($info)
try {
    $stdout = $process.StandardOutput.ReadLineAsync()
    $stderr = $process.StandardError.ReadLineAsync()
    $deadline = [datetime]::UtcNow.AddMinutes(20)
    while ($stdout -or $stderr) {
        $pending = [Threading.Tasks.Task[]]@($stdout,$stderr | Where-Object { $_ })
        $left = $deadline - [datetime]::UtcNow
        if ($left.TotalSeconds -le 0 -or [Threading.Tasks.Task]::WaitAny($pending,$left) -lt 0) {
            throw 'Timed out waiting for the native listener.'
        }
        if ($stdout -and $stdout.IsCompleted) {
            $line = $stdout.Result
            $stdout = if ($null -ne $line) { $process.StandardOutput.ReadLineAsync() }
        } else {
            $line = $stderr.Result
            $stderr = if ($null -ne $line) { $process.StandardError.ReadLineAsync() }
        }
        if ($null -eq $line) { continue }
        Add-Content -LiteralPath "$out/startup.log" -Value $line
        if ($line.Contains("listening on $root ")) { break }
    }
    if (!$stdout -and !$stderr) { throw "Server exited before listening. See $out/startup.log." }
    # Finish any pending ReadLineAsync before reading to EOF on that stream.
    Add-Type -TypeDefinition @"
using System.IO;
using System.Threading.Tasks;
public static class NativeServerLog {
    public static async Task Drain(Task<string> first, StreamReader reader) {
        if (first == null) return;
        await first.ConfigureAwait(false);
        while (await reader.ReadLineAsync().ConfigureAwait(false) != null) {}
    }
}
"@
    $drainOut = [NativeServerLog]::Drain($stdout,$process.StandardOutput)
    $drainErr = [NativeServerLog]::Drain($stderr,$process.StandardError)
    $live = Invoke-RestMethod "$root/v1/models" -TimeoutSec 30
    if ($live.data.id -cnotcontains $model) { throw "Expected $model at $root." }
    $expected = if ($Variant -eq 'FastQ') { 'nvfp4_mul' } else { 'fp8_e4m3fn_b128' }
    if ($live.data.Count -ne 1 -or $live.data[0].meta.ftype -cne $expected) {
        throw "Expected one $expected model at $root."
    }
    $live | ConvertTo-Json -Depth 10 | Set-Content "$out/models.json"
    & "$PSScriptRoot/Test-Qwen4Chat.ps1" -Root $root -Model $model -OutDir $out
    if ($Quality) {
        & $Python "$PSScriptRoot/qwen4_quality.py" --root $root --model $model --suite $Quality --out "$out/quality.jsonl"
        if ($LASTEXITCODE) { throw "Quality run failed for $model." }
    }
    $suites = @(if ($CollectMiss) { 'miss' }; if ($CollectSanity) { 'sanity' }; if ($CollectCodingAnswers) { 'history' })
    foreach ($suite in $suites) {
        & $Python "$PSScriptRoot/qwen4_retry.py" --suite $suite --port $Port --model $model --out $out
        if ($LASTEXITCODE) { throw "Coding retry failed for $model." }
    }
    if ($Measure -and (Test-Path -LiteralPath "$out.no-timing")) {
        Write-Host "Skipping the requested speed run on a shared host ($out.no-timing)."
    } elseif ($Measure) {
        & "$PSScriptRoot/Test-Speed.ps1" -Profile 'qwen4-native' -ModelId $model -Root $root -OutDir "$out/speed" -ShortOnly -Repeats 2
    }
} finally {
    if (!$process.HasExited) { $process.Kill($true); $process.WaitForExit() }
    $process.Dispose()
}
