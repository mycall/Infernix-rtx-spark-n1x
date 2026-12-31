#Requires -Version 7.2
# Explicit acquisition only. No server or converter calls this script.
[CmdletBinding()]
param(
    [string]$Directory = (Join-Path $HOME 'models'),
    [ValidateSet('target','bf16','draft')][string[]]$Source = @('target','bf16','draft'),
    [ValidateRange(1,8)][int]$Workers = 2,
    [switch]$Status
)
$ErrorActionPreference = 'Stop'
$pins = Get-Content -LiteralPath "$PSScriptRoot/flash_next/qwen4_35b_sources.json" -Raw | ConvertFrom-Json -AsHashtable
$names = @{target='Qwen4-35B-A3B-FP8';bf16='Qwen4-35B-A3B-PLE';draft='Qwen4-35B-A3B-FP8-Draft'}
foreach ($key in $Source) {
    $dest = Join-Path $Directory $names[$key]
    $pin = $pins[$key]
    $files = @($pin.files.Keys)
    $missing = @(foreach ($name in $files) {
        $file = [IO.FileInfo]::new((Join-Path $dest $name))
        if (!$file.Exists -or $file.Length -ne $pin.files[$name][0]) { $name }
    })
    $total = ($files | ForEach-Object { $pin.files[$_][0] } | Measure-Object -Sum).Sum
    $missingBytes = [long](($missing | ForEach-Object { $pin.files[$_][0] } | Measure-Object -Sum).Sum)
    $complete = [long]$total - $missingBytes
    $partial = @{}
    $cache = Join-Path $dest '.cache/huggingface/download'
    if ($missing.Count -and (Test-Path -LiteralPath $cache)) {
        # Hub temporary names contain the source digest and sometimes a retry suffix.
        # Count the longest copy of each missing file once. Ignore older revisions.
        $sizes = @{}
        foreach ($name in $missing) { $sizes[$pin.files[$name][1]] = [long]$pin.files[$name][0] }
        foreach ($item in Get-ChildItem -LiteralPath $cache -File -Force -Recurse -Filter '*.incomplete') {
            if ($item.Name -notmatch '\.([a-f0-9]{64}|[a-f0-9]{40})(?:\.[^.]+)?\.incomplete$') { continue }
            $hash = $Matches[1]
            if (!$sizes.ContainsKey($hash)) { continue }
            # Windows directory listings can lag behind the writer. Use a shared read
            # handle so the downloader can keep writing or rename the completed shard.
            try {
                $stream = [IO.File]::Open($item.FullName, 'Open', 'Read', 'ReadWrite,Delete')
                try { $length = $stream.Length } finally { $stream.Dispose() }
            } catch [IO.FileNotFoundException] {
                continue
            } catch [IO.IOException] {
                Write-Warning "Cannot read live size for $($item.Name). Using the directory entry."
                $length = $item.Length
            }
            $partial[$hash] = [Math]::Max([long]$partial[$hash], [Math]::Min($length, $sizes[$hash]))
        }
    }
    $partialBytes = [long](($partial.Values | Measure-Object -Sum).Sum)
    $remaining = $missingBytes - $partialBytes
    # Reserve 100% for zero bytes remaining, even on the last few kilobytes.
    $done = if ($remaining -eq 0) { 100.0 } else {
        [Math]::Min(99.999, [Math]::Round(100.0 * (1 - $remaining / $total), 3))
    }
    [pscustomobject]@{
        Source = $key
        DonePercent = $done
        RemainingBytes = $remaining
        CompleteFilesBySize = $files.Count - $missing.Count
        Files = $files.Count
        CompleteBytes = $complete
        PartialFiles = $partial.Count
        PartialBytes = $partialBytes
        ObservedBytes = $complete + $partialBytes
        ExpectedBytes = $total
        Directory = $dest
    }
    if ($Status -or !$missing.Count) { continue }
    & hf download $pin.repo --revision $pin.revision --local-dir $dest --max-workers $Workers @missing
    if ($LASTEXITCODE) { throw "Download failed for $key. Rerun to resume." }
}
