#requires -Version 7.2
[CmdletBinding()]
param(
    [ValidateSet('infernix-hc4','infernix-fastq','qwen38fn-best','ds4-native','qwen4-native')][string]$Profile = 'infernix-hc4',
    [ValidateSet('infernix-fastq','qwen4-35b-fp8','qwen4-35b-fp8-P12','qwen4-35b-fp8-BF16')][string]$ModelId,
    [string]$Root,
    [string]$OutDir = (Join-Path $env:LOCALAPPDATA ("infernix-bench/speed-" + $Profile + "-" + (Get-Date -Format yyyyMMdd-HHmmss))),
    [string]$N1xAi = (Join-Path $PSScriptRoot '../../../n1x-ai'),
    [ValidateRange(1024,250000)][int[]]$ContextTokens = @(32000,250000),
    [ValidateSet(1,2,4,8)][int[]]$Concurrency = @(1,2),
    [ValidateRange(1,20)][int]$Repeats = 2,
    [string]$ContainerName,
    [string]$ImageArchive,
    [string]$FastQModelPath,
    [string]$FastQNgramPath,
    [switch]$ExactDraftExperts,
    [switch]$CachePairs,
    [ValidateSet(1048576)][int]$KvCapacity,
    [switch]$ShortOnly,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$fastq = $Profile -eq 'infernix-fastq'
if ($CachePairs -and ($ShortOnly -or $Profile -eq 'ds4-native')) {
    throw '-CachePairs requires the Infernix or vLLM long-context workload. Native DS4 calibrates with generation requests.'
}
if ($ExactDraftExperts -and !$fastq) { throw '-ExactDraftExperts requires the infernix-fastq profile.' }
$infer = $fastq -or $Profile -eq 'infernix-hc4'
$nativeQwen = $Profile -eq 'qwen4-native'
if ($nativeQwen -and (!$ModelId -or !$Root -or !([uri]$Root).IsLoopback -or $ContainerName -or $CachePairs)) {
    throw 'qwen4-native needs an explicit loopback -Root and -ModelId with no container options.'
}
if ($ModelId -and !$nativeQwen) { throw '-ModelId requires qwen4-native.' }
$model = if ($nativeQwen) { $ModelId } elseif ($infer) { $Profile } else { 'qwen/qwen38fn-best' }
if (!$Root) { $Root = if ($Profile -eq 'ds4-native') { 'http://127.0.0.1:8081' } elseif ($infer) { 'http://127.0.0.1:8001' } else { 'http://127.0.0.1:8000' } }
$Root = $Root.TrimEnd('/')
if ($CachePairs -and !([uri]$Root).IsLoopback) {
    throw 'Paired comparisons inspect the local WSLC image and require a loopback endpoint.'
}
if ($KvCapacity -and (!$infer -or $Root -ne 'http://127.0.0.1:8001')) {
    throw '-KvCapacity requires the default local Infernix endpoint.'
}
if ($ShortOnly) {
    if ($PSBoundParameters.ContainsKey('ContextTokens') -or $PSBoundParameters.ContainsKey('Concurrency')) {
        throw 'Use -ShortOnly by itself to select the inventory and fixed128 workloads.'
    }
    $ContextTokens = @()
    $Concurrency = @()
}
elseif (!$ContextTokens.Count -or !$Concurrency.Count) { throw 'Select at least one context and concurrency.' }
if (Test-Path -LiteralPath $OutDir) { throw "Choose a new output directory: $OutDir" }
$out = (New-Item -ItemType Directory -Path $OutDir).FullName
$archive = Join-Path $PSScriptRoot '20261123-native-context-8g.tar.gz'
$revision = '38cd44291cd3f0a74a7aa0bbd9a5f46630ff1c1b'
& tar -xzf $archive -C $out replay.ps1 responses.jsonl native-0-fixed128.json LongTools.patch
if ($LASTEXITCODE) { throw 'Cannot unpack archived workload.' }
if ($model -ne 'infernix-hc4') {
    $path = Join-Path $out 'replay.ps1'
    $replay = (Get-Content -Raw $path).Replace("'infernix-hc4'", "'$model'")
    if ($Profile -eq 'ds4-native') {
        # The native server can run with Prometheus disabled. These two snapshots
        # sit outside the scored requests and are optional for this backend.
        $replay = $replay -replace '(?m)^Metrics (before|after)\s*$', ''
    }
    $replay | Set-Content $path
}
if (!$ShortOnly) {
    & git -C $N1xAi archive --format=zip "--output=$out/client.zip" "${revision}:benchmarks/Client"
    if ($LASTEXITCODE) { throw "The benchmark client requires n1x-ai commit $revision." }
    $client = Join-Path $out 'client'
    Expand-Archive -LiteralPath "$out/client.zip" -DestinationPath $client
    if ($infer -or $nativeQwen -or $Profile -eq 'ds4-native') {
        $clientPatch = if ($infer -or $nativeQwen) { "$out/LongTools.patch" } else { "$PSScriptRoot/ds4-native-long-tools.patch" }
        if ($fastq -or $nativeQwen) {
            (Get-Content -Raw $clientPatch).Replace('infernix-hc4', $model) | Set-Content $clientPatch
        }
        # Give git apply its own root even when the output lives inside another repository.
        & git -C $client init --quiet
        if ($LASTEXITCODE) { throw 'Cannot initialize the extracted client.' }
        & git -C $client apply --ignore-space-change $clientPatch
        if ($LASTEXITCODE) { throw "Cannot apply $Profile client adaptation." }
    }
    if ($CachePairs) {
        if (!$infer) {
            & git -C $client init --quiet
            if ($LASTEXITCODE) { throw 'Cannot initialize the extracted client.' }
        }
        & git -C $client apply --ignore-space-change "$PSScriptRoot/cache-pairs.patch"
        if ($LASTEXITCODE) { throw 'Cannot apply paired cache workload.' }
    }
    $projectPath = Join-Path $client 'Client.csproj'
    [xml]$project = Get-Content -Raw $projectPath
    $project.Project.PropertyGroup.TargetFramework = 'net11.0'
    $project.Save($projectPath)
    & dotnet build $projectPath -c Release -o "$out/bin"
    if ($LASTEXITCODE) { throw 'Benchmark client build failed.' }
}
$control = Get-Content -Raw "$out/native-0-fixed128.json" | ConvertFrom-Json
$control.request.model = $model
if ($PrepareOnly) { Write-Output "Prepared workloads in $out"; return }

. "$PSScriptRoot/SpeedMetrics.ps1"
function Invoke-SpeedMatrix {
    if (!([uri]$Root).IsLoopback) { Measure-SpeedMatrix; return }
    $sampler = Start-Process nvidia-smi -ArgumentList '--id=0','--query-gpu=timestamp,memory.total,memory.used,memory.free,utilization.gpu,clocks.sm,temperature.gpu,power.draw','--format=csv,nounits','-l','1' -WindowStyle Hidden -PassThru -RedirectStandardOutput "$out/gpu.csv" -RedirectStandardError "$out/gpu-errors.log"
    try { Measure-SpeedMatrix }
    finally {
        try {
            if (!$sampler.HasExited) { $sampler.Kill(); $sampler.WaitForExit() }
            elseif ($sampler.ExitCode) { Write-Warning "GPU sampling exited with code $($sampler.ExitCode). See gpu-errors.log." }
        } finally { $sampler.Dispose() }
        $free = @(Import-Csv "$out/gpu.csv" | ForEach-Object {
            if ($_.'memory.free [MiB]' -match '^\d+$') { [int]$_.'memory.free [MiB]' }
        })
        if ($free.Count) {
            $minimum = ($free | Measure-Object -Minimum).Minimum
            @{samples=$free.Count; sample_interval_s=1; minimum_sampled_free_mib=$minimum;
              sampled_below_4gib=($minimum -lt 4096)} | ConvertTo-Json | Set-Content "$out/gpu-summary.json"
        }
    }
}
function Measure-SpeedMatrix {
    Assert-ExclusiveLocalEndpoint
    $gpu = & nvidia-smi --id=0 --query-gpu=name,driver_version,memory.total --format=csv
    if ($LASTEXITCODE) { throw 'Cannot identify GPU partition.' }
    if (($CachePairs -or $infer) -and !$ContainerName) {
        $ContainerName = switch ($Profile) {
            'infernix-hc4' { 'infernix-n1x-hc4-256k' }
            'infernix-fastq' { 'infernix-n1x-fastq-mtp' }
            'qwen38fn-best' { 'n1x-qwen38fn-best' }
        }
    }
    $engine = if ($ContainerName) {
        $inspect = & wslc inspect $ContainerName -f json
        if ($LASTEXITCODE) { throw "Cannot inspect $ContainerName" }
        $container = ($inspect | ConvertFrom-Json)[0]
        if ($infer) {
            $cmd = @($container.Config.Cmd)
            $kv = [array]::IndexOf($cmd, '--kv-capacity')
            if (!([uri]$Root).IsLoopback -or $kv -lt 0 -or $cmd[$kv + 1] -ne '1048576') {
                throw 'Infernix speed tests require a verified local 1,048,576-token KV pool.'
            }
        }
        if ($CachePairs -or $infer) {
            $port = ([uri]$Root).Port
            $bindings = @($container.Ports.PSObject.Properties | Where-Object Name -like '*/tcp' | ForEach-Object { $_.Value })
            if (!$container.State.Running -or "$port" -notin $bindings.HostPort) {
                throw "$ContainerName must be running and publishing port $port for this comparison."
            }
            $metadata = wslc image inspect $container.Image -f json
            if ($LASTEXITCODE) { throw "Cannot inspect the running container's image $($container.Image)." }
            Assert-Cuda135Image (($metadata | ConvertFrom-Json)[0].Config)
        }
        $container | Select-Object Image,@{n='command';e={$_.Config.Cmd}},@{n='cuda_image_version';e={Get-CudaImageVersion $_.Config}},
            @{n='draft_expert_prune';e={$_.Config.Env -match '^INFERNIX_DRAFT_EXPERT_PRUNE='}}
    }
    $nativeProcess = if ($nativeQwen) {
        $port = ([uri]$Root).Port
        $server = @(Get-CimInstance Win32_Process -Filter "Name = 'infernix-serve.exe'" | Where-Object {
            $_.CommandLine -match "(?:^|\s)--port\s+$port(?:\s|$)" -and
            $_.CommandLine -match "(?:^|\s)--model-id\s+$model(?:\s|$)"
        })
        if ($server.Count -ne 1) { throw "Cannot identify the native $model server on port $port." }
        $server | Select-Object ProcessId,Name,ExecutablePath,CommandLine
    } elseif ($Profile -eq 'ds4-native' -and ([uri]$Root).IsLoopback) {
        $port = ([uri]$Root).Port
        $server = @(Get-CimInstance Win32_Process -Filter "Name = 'ds4-server.exe'" | Where-Object {
            $_.CommandLine -match "(?:^|\s)--port\s+$port(?:\s|$)" -and
            $_.CommandLine -match '(?:^|\s)--profile\s+qwen38fn-best(?:\s|$)'
        })
        if ($server.Count -ne 1) { throw "Cannot identify the native qwen38fn-best server on port $port." }
        $server | Select-Object ProcessId,Name,ExecutablePath,CommandLine
    }
    @{profile=$Profile; native_process=$nativeProcess; root=$Root; models=$models; gpu=$gpu; container=$engine
      source_checkout=(git -C $PSScriptRoot rev-parse HEAD); client_revision=$revision
      started=(Get-Date).ToString('o'); contexts=$ContextTokens; concurrency=$Concurrency
      repeats=$Repeats; cache_pairs=[bool]$CachePairs; power_scheme=(powercfg /getactivescheme)} | ConvertTo-Json -Depth 12 | Set-Content "$out/host.json"

    $rows = [Collections.Generic.List[object]]::new()
    function Add-Score($row) {
        $row.profile = $Profile
        $rows.Add($row)
        $row | ConvertTo-Json -Depth 8 -Compress | Add-Content "$out/scores.jsonl"
    }
    function Measure-Short([int]$trial) {
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $row = [ordered]@{workload='inventory'; trial=$trial; planned=1; correct=0}
        try {
            & "$out/replay.ps1" -Variant inventory -Root $Root -Trial $trial -Repeat ($trial % 2) | Out-Null
            $report = Get-Content -Raw "$out/inventory-$trial.json" | ConvertFrom-Json
            $row.correct = [int]$report.correct
            $row.setup_s = $report.rows[0].wall_s
            $row.followup_s = $report.task_s
            $row.workflow_s = $row.setup_s + $row.followup_s
            $row.cached_tokens = @($report.rows | ForEach-Object { $_.response.usage.prompt_tokens_details.cached_tokens })
            $row.output_tokens = @($report.rows.response.usage.completion_tokens)
        } catch { $row.error = $_.Exception.Message }
        $row.elapsed_s = $clock.Elapsed.TotalSeconds
        Add-Score $row

        $row = [ordered]@{workload='fixed128'; trial=$trial; planned=1; correct=0}
        $body = $control.request | ConvertTo-Json -Depth 10 -Compress
        $clock.Restart()
        try {
            $r = Invoke-RestMethod "$Root/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 300
            $row.elapsed_s = $clock.Elapsed.TotalSeconds
            $r | ConvertTo-Json -Depth 18 | Set-Content "$out/fixed-$trial.json"
            $row.output_tokens = $r.usage.completion_tokens
            $row.correct = [int]($row.output_tokens -eq 128 -and $r.choices[0].finish_reason -eq 'length' -and
                $r.choices[0].message.content -ceq $control.rows[0].response.choices[0].message.content)
            $row.server_decode_tps = $r.timings.predicted_per_second
            $row.cached_tokens = $r.usage.prompt_tokens_details.cached_tokens
            $row.end_to_end_tps = $row.output_tokens / $row.elapsed_s
        } catch { $row.error = $_.Exception.Message; $row.elapsed_s = $clock.Elapsed.TotalSeconds }
        Add-Score $row
    }
    foreach ($trial in 1..(3*$Repeats)) { Measure-Short ($trial-1) }

    # Keep two histories even at C1 so serial and parallel rows score identical work.
    $sessions = [Math]::Max(2, ($Concurrency | Measure-Object -Maximum).Maximum)
    $groupsPerCell = if ($CachePairs) { 2 * $Repeats } else { $Repeats }
    foreach ($target in ($ContextTokens | Select-Object -Unique)) {
        foreach ($c in ($Concurrency | Select-Object -Unique)) {
            $dir = "$out/long-$target-c$c"
            & dotnet "$out/bin/Client.dll" near-full --url $Root --host "$out/host.json" --out $dir --target $target --concurrency $c --sessions $sessions --turns 3 --repeats $groupsPerCell *> "$dir.log"
            $code = $LASTEXITCODE
            $groups = if (Test-Path "$dir/summary.json") { Get-Content -Raw "$dir/summary.json" | ConvertFrom-Json }
            foreach ($i in 0..($groupsPerCell-1)) {
                $g = $groups | Where-Object { $_.repeat -eq $i }
                $partial = $false
                if (!$g -and (Test-Path "$dir/partial-group.json")) {
                    $candidate = Get-Content -Raw "$dir/partial-group.json" | ConvertFrom-Json
                    if ($candidate.repeat -eq $i) { $g = $candidate; $partial = $true }
                }
                $row = [ordered]@{workload="long-$target-c$c";trial=$i; planned=3*$sessions;correct=0;client_exit=$code}
                if ($CachePairs) {
                    $row.pair = [int][math]::Floor($i / 2)
                    $row.cache_phase = if ($i % 2) { 'replay' } else { 'fresh' }
                    $row.workload += '-' + $row.cache_phase
                }
                if ($infer -or $nativeQwen) { $row.engine_counters = Get-InfernixGroupCounters $dir "r$i-c$c" }
                if ($g) {
                    if ($partial) { $row.error = "Incomplete telemetry; task scores recovered from partial group." }
                    $row.correct = $g.correct_tasks
                    $row.elapsed_s = $g.elapsed_s
                    $row.correct_tasks_per_min = 60*$g.correct_tasks/$g.elapsed_s
                    $requests = @($g.sessions | ForEach-Object { $_.requests } | Where-Object { $_ })
                    $row.first_selection_ttft_s = @($requests | Where-Object phase -eq 'cold-selection' | ForEach-Object client_ttft_s)
                    $row.continuation_ttft_s = @($requests | Where-Object phase -eq 'tool-continuation' | ForEach-Object client_ttft_s)
                    $row.worst_request_ttft_s = ($requests.client_ttft_s | Measure-Object -Maximum).Maximum
                    $row.first_selection_cached_tokens = @($requests | Where-Object phase -eq 'cold-selection' | ForEach-Object { $_.usage.prompt_tokens_details.cached_tokens })
                } else { $row.correct = $null; $row.error = "Missing completed group; inspect $dir.log and partial records." }
                Add-Score $row
            }
        }
    }
    function Median($values) {
        $v = @($values | Where-Object { $null -ne $_ } | Sort-Object)
        if ($v.Count) { ($v[[int][math]::Floor(($v.Count-1)/2)] + $v[[int][math]::Floor($v.Count/2)]) / 2 }
    }
    $summary = foreach ($group in ($rows | Group-Object { $_.workload })) {
        $ok = @($group.Group | Where-Object { $_.correct -eq $_.planned })
        [pscustomobject]@{profile=$Profile; workload=$group.Name; correct=($group.Group.correct | Measure-Object -Sum).Sum
            planned=($group.Group.planned | Measure-Object -Sum).Sum
            unscored_tasks=($group.Group.Where({ $null -eq $_.correct }).planned | Measure-Object -Sum).Sum
            completed_work_median_s=Median @($ok | ForEach-Object { if ($_.workload -eq 'inventory') {$_.workflow_s} else {$_.elapsed_s} })
            followup_median_s=Median @($ok | ForEach-Object { $_.followup_s })
            server_decode_median_tps=Median @($ok | ForEach-Object { $_.server_decode_tps })}
    }
    $summary | Export-Csv "$out/summary.csv"
    $summary | Format-Table -AutoSize
    if ($rows.Where({ $_.correct -ne $_.planned -or $_.client_exit -or $_.error }).Count) { throw "Incomplete qualification. Results retained in $out" }
}

function Assert-ExclusiveLocalEndpoint {
    $endpoint = [uri]$Root
    if (!$endpoint.IsLoopback) { return }
    foreach ($port in 8000,8001,8081) {
        if ($port -eq $endpoint.Port) { continue }
        $socket = [Net.Sockets.TcpClient]::new()
        try {
            $socket.ConnectAsync('127.0.0.1', $port).WaitAsync([timespan]::FromSeconds(3)).GetAwaiter().GetResult()
            throw "Another comparison port is listening ($port). Stop its server before measuring $Profile."
        } catch [Net.Sockets.SocketException] {
            if ($_.Exception.GetBaseException().SocketErrorCode -ne 'ConnectionRefused') { throw }
        } finally { $socket.Dispose() }
    }
}

$mutex = [Threading.Mutex]::new($false, 'Local\N1xQwenSpeedMatrix')
$acquired = $false
try {
    try { $acquired = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $acquired = $true }
    if (!$acquired) { throw 'Another Qwen speed matrix is in progress.' }
    Assert-ExclusiveLocalEndpoint
    try {
        $models = Invoke-RestMethod "$Root/v1/models" -TimeoutSec 10
    } catch {
        $cause = $_.Exception.GetBaseException()
        if (!$infer -or $Root -ne 'http://127.0.0.1:8001' -or
            $cause -isnot [Net.Sockets.SocketException] -or $cause.SocketErrorCode -ne 'ConnectionRefused') { throw }
        . "$PSScriptRoot/Invoke-SpeedSession.ps1"
        Invoke-SpeedSession
        return
    }
    if ($models.data.id -cnotcontains $model) { throw "Expected $model at $Root. Found: $($models.data.id -join ', ')." }
    if ($nativeQwen) {
        $expectedType = if ($model -eq 'infernix-fastq') { 'nvfp4_mul' } else { 'fp8_e4m3fn_b128' }
        if ($models.data.Count -ne 1 -or $models.data[0].meta.ftype -cne $expectedType) {
            throw "Expected one $expectedType target at $Root."
        }
    }
    if ($KvCapacity -or $ExactDraftExperts) { throw 'Launch overrides require a disposable Infernix server. Stop the existing endpoint first.' }
    Invoke-SpeedMatrix
} finally {
    if ($acquired) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
