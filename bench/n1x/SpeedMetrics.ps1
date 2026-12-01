function Get-CudaImageVersion($Config) {
    $entry = @($Config.Env | Where-Object { $_ -cmatch '^CUDA_VERSION=' })
    if ($entry.Count -eq 1) { return $entry[0].Substring('CUDA_VERSION='.Length) }
}

function Assert-Cuda135Image($Config) {
    $version = Get-CudaImageVersion $Config
    if ($version -notmatch '^13\.5(?:\.\d+)?$') {
        throw "The comparison requires a CUDA 13.5 image. Found CUDA_VERSION='$version'."
    }
}

# LongTools takes these server snapshots immediately before and after each group.
function Get-InfernixGroupCounters([string]$Directory, [string]$Group) {
    $names = [ordered]@{
        computed_prefill_tokens = 'infernix_prefill_tokens_total'
        delivered_decode_tokens = 'infernix_decode_tokens_total'
        prefill_execution_s = 'infernix_execution_seconds_total{kind="prefill"}'
        decode_execution_s = 'infernix_execution_seconds_total{kind="decode"}'
        draft_tokens = 'infernix_spec_decode_draft_tokens_total'
        accepted_draft_tokens = 'infernix_spec_decode_accepted_tokens_total'
    }
    foreach ($width in 1..8) {
        $names["rounds_c$width"] = 'infernix_decode_batch_rounds_total{batch="' + $width + '"}'
        $names["decode_s_c$width"] = 'infernix_decode_batch_seconds_total{batch="' + $width + '"}'
    }
    $snapshots = foreach ($side in 'before','after') {
        $path = Join-Path $Directory "$Group-$side.prom"
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { return }
        $values = @{}
        foreach ($line in [IO.File]::ReadLines($path)) {
            if ($line -match '^(infernix_[^\s]+)\s+(\S+)$') {
                $value = 0.0
                if ([double]::TryParse($Matches[2], [Globalization.NumberStyles]::Float,
                        [Globalization.CultureInfo]::InvariantCulture, [ref]$value)) {
                    $values[$Matches[1]] = $value
                }
            }
        }
        $values
    }
    $before, $after = $snapshots
    $start = 'infernix_server_start_time_seconds'
    if (!$before.ContainsKey($start) -or $before[$start] -ne $after[$start]) { return }
    $deltas = [ordered]@{}
    foreach ($key in $names.Keys) {
        $name = $names[$key]
        $deltas[$key] = if ($before.ContainsKey($name) -and $after.ContainsKey($name) -and
                [double]::IsFinite($before[$name]) -and [double]::IsFinite($after[$name]) -and
                $after[$name] -ge $before[$name]) { $after[$name] - $before[$name] }
    }
    return $deltas
}
