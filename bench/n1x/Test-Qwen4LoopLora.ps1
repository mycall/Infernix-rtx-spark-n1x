#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$LoraDirectory,
    [Parameter(Mandatory)][string]$CodingFixtures,
    [string]$LoopAdapter = (Join-Path $HOME 'models/Looped-Qwen4-35B-A3B/Qwen4-35B-A3B-step40-loop.infernix'),
    [string]$ModelDirectory = (Join-Path $HOME 'models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix'),
    [string]$DraftPath = (Join-Path $HOME 'models/Qwen4-35B-A3B-DFlash2-Infernix/Qwen4-35B-A3B-DFlash2-Infernix.infernix'),
    [string]$Executable = (Join-Path $PSScriptRoot '../../build-win-arm64/apps/infernix-serve.exe'),
    [string]$Python = 'python',
    [string[]]$HanIds = @('de_01','de_02','ru_01','es_01'),
    [ValidateCount(2,2)][int[]]$CodingIndices = @(21,28),
    [ValidateRange(1,10)][int]$Repeats = 1,
    [ValidateRange(1,65535)][int]$Port = 18754,
    [ValidateRange(1,32768)][int]$ThinkingBudget = 1024,
    [ValidateRange(2,32768)][int]$MaxTokens = 4096,
    [double]$LoraScale = 0.8,
    [string]$OutDir = (Join-Path $env:LOCALAPPDATA ("infernix-bench/loop-lora-" + (Get-Date -Format yyyyMMdd-HHmmss))),
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
if ($ThinkingBudget -ge $MaxTokens) { throw 'ThinkingBudget must leave room within MaxTokens for the answer.' }
if (@($HanIds | Select-Object -Unique).Count -ne 4 -or $HanIds.Count -ne 4 -or
    $CodingIndices[0] -eq $CodingIndices[1]) { throw 'Supply four distinct Han IDs and two distinct coding indices.' }
if (Test-Path -LiteralPath $OutDir) { throw "Choose a new output directory. Already exists at $OutDir" }
$fixtureDir = (Get-Item -LiteralPath $CodingFixtures).FullName
$codingPlan = Get-Content -LiteralPath (Join-Path $fixtureDir 'plan.json') -Raw | ConvertFrom-Json
$readHan = @'
import json, runpy, sys
namespace = runpy.run_path(sys.argv[1])
prompts = {key: prompt for group in namespace["PROMPTS"].values() for key, prompt in group}
print(json.dumps({"prompts": {key: prompts[key] for key in sys.argv[2:]},
                  }))
'@
$hanData = & $Python -c $readHan "$repo/tools/quality/han_contamination_gate.py" @HanIds
if ($LASTEXITCODE) { throw 'Unable to load the Han gate fixtures.' }
$hanPrompts = ($hanData | ConvertFrom-Json -AsHashtable).prompts
$cases = foreach ($id in $HanIds) {
    @{ id = $id; kind = 'han'; prompt = $hanPrompts[$id] }
}
$cases += foreach ($index in $CodingIndices) {
    $task = @($codingPlan.tasks | Where-Object index -eq $index)
    if ($task.Count -ne 1) { throw "Missing or duplicate LiveCodeBench index $index in plan.json." }
    $path = Join-Path $fixtureDir ('task-{0:00}.json' -f $index)
    $fixture = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($fixture.prompt)))
    if ($hash -ne $task[0].prompt_sha256 -or !$fixture.tests.inputs.Count) { throw "Invalid frozen fixture $path" }
    @{ id = "lcb-$index"; kind = 'coding'; prompt = $fixture.prompt; tests = $fixture.tests; source_id = $task[0].id }
}
$arms = @(
    @{ name = 'stock'; loop = $false; lora = $false }
    @{ name = 'loop'; loop = $true; lora = $false }
    @{ name = 'lora'; loop = $false; lora = $true }
    @{ name = 'both'; loop = $true; lora = $true }
)
$request = @{ model = 'infernix-fastq'; temperature = 0; top_p = 1; seed = 42
    reasoning_effort = 'xhigh'; thinking_budget = $ThinkingBudget; max_tokens = $MaxTokens }
$out = (New-Item -ItemType Directory -Path $OutDir).FullName
@{ cases = $cases; arms = $arms; repeats = $Repeats; request = $request; kv_capacity = 1048576
    lora_scale = $LoraScale; port = $Port; git_head = (git -C $repo rev-parse HEAD)
    power_scheme = (powercfg /getactivescheme); fixture_plan = $codingPlan.data_sha256
} | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath "$out/plan.json"
Write-Host "Results directory $out"
if ($PlanOnly) { return }

$stem = 'Qwen4-35B-A3B-NVFP4'
$exe = (Get-Item -LiteralPath $Executable).FullName
$model = (Get-Item -LiteralPath (Join-Path $ModelDirectory "$stem-FastQ-RHT16-Infernix.infernix")).FullName
$ngram = (Get-Item -LiteralPath (Join-Path $ModelDirectory "$stem-Infernix.infernix.ngram")).FullName
$draft = (Get-Item -LiteralPath $DraftPath).FullName
$loop = (Get-Item -LiteralPath $LoopAdapter).FullName
$lora = (Get-Item -LiteralPath $LoraDirectory).FullName
foreach ($file in 'adapter_config.json','adapter_model.safetensors') {
    $null = Get-Item -LiteralPath (Join-Path $lora $file)
}
& $Python -c 'from evalscope.benchmarks.live_code_bench import extract_utils, testing_util'
if ($LASTEXITCODE) { throw 'Use -Python with the existing EvalScope LiveCodeBench environment.' }
@{ executable_sha256 = (Get-FileHash -LiteralPath $exe).Hash
   loop_adapter_sha256 = (Get-FileHash -LiteralPath $loop).Hash
   lora_weights_sha256 = (Get-FileHash -LiteralPath (Join-Path $lora 'adapter_model.safetensors')).Hash
   lora_config_sha256 = (Get-FileHash -LiteralPath (Join-Path $lora 'adapter_config.json')).Hash
} | ConvertTo-Json | Set-Content "$out/artifacts.json"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | Set-Content "$out/gpu.csv"
}
$help = & $exe --help 2>&1 | Out-String
if ($LASTEXITCODE -or $help -notmatch '--lora-scale' -or $help -notmatch '--loop-adapter') {
    throw 'Build the native server with both LoRA and loop support before running the matrix.'
}
$common = @($model, '--model-id', $request.model, '--host', '127.0.0.1', '--port', $Port,
    '--max-context', '262144', '--max-concurrency', '1', '--kv-capacity', '1048576', '--kv-dtype', 'int8',
    '--prefill-chunk', '16384', '--host-context-mib', '4096', '--vision', '--expert-a4-activations',
    '--ngram-volume', $ngram, '--ngram-residency', 'volume', '--ngram-cache-mib', '256',
    '--ngram-draft-tokens', '31', '--ngram-min-match', '8',
    '--spec', 'dflash2', '--draft-model', $draft, '--draft-tokens', 'auto', '--lm-head-draft')
$root = "http://127.0.0.1:$Port"
. "$PSScriptRoot/SpeedMetrics.ps1"
# UTF-16 representation of the existing Han gate's Unicode ranges.
$hanRegex = '[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]|[\uD840-\uD879][\uDC00-\uDFFF]|\uD87A[\uDC00-\uDFEF]|[\uD880-\uD887][\uDC00-\uDFFF]|\uD888[\uDC00-\uDFAF]'
$mutex = [Threading.Mutex]::new($false, 'Local\N1xQwenSpeedMatrix')
$acquired = $false
$failed = $false
try {
    try { $acquired = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $acquired = $true }
    if (!$acquired) { throw 'Another Infernix benchmark owns the GPU benchmark lock.' }
    foreach ($repeat in 1..$Repeats) {
        $order = if ($repeat % 2) { $arms } else { $arms[3..0] }
        foreach ($arm in $order) {
            $listener = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
            if ($listener.Port | Where-Object { $_ -in @(8000,8001,8081,18002,$Port) }) {
                throw 'Stop existing comparison servers before running the matrix.'
            }
            $dir = (New-Item -ItemType Directory -Path "$out/r$repeat-$($arm.name)").FullName
            $options = @($common)
            if ($arm.loop) { $options += @('--loop-adapter', $loop, '--loop-passes', '3') }
            if ($arm.lora) { $options += @('--lora', $lora, '--lora-scale', $LoraScale.ToString([Globalization.CultureInfo]::InvariantCulture)) }
            @{ executable = $exe; args = $options; experts_on_gpu = 1; draft_expert_prune = '0.10'
               ngram_parallel_gather = 1 } | ConvertTo-Json | Set-Content "$dir/launch.json"
            $start = [Diagnostics.ProcessStartInfo]::new($exe)
            $start.UseShellExecute = $false
            $start.CreateNoWindow = $true
            $start.RedirectStandardOutput = $true
            $start.RedirectStandardError = $true
            $start.Environment['INFERNIX_EXPERTS_ON_GPU'] = '1'
            $start.Environment['INFERNIX_DRAFT_EXPERT_PRUNE'] = '0.10'
            $start.Environment['INFERNIX_TMP_NGRAM_PARALLEL_GATHER'] = '1'
            foreach ($arg in $options) { $start.ArgumentList.Add([string]$arg) }
            $server = [Diagnostics.Process]::Start($start)
            $stdout = [IO.File]::Create("$dir/server.stdout.log")
            $stderr = [IO.File]::Create("$dir/server.stderr.log")
            $copyOut = $server.StandardOutput.BaseStream.CopyToAsync($stdout)
            $copyErr = $server.StandardError.BaseStream.CopyToAsync($stderr)
            try {
                $deadline = [datetime]::UtcNow.AddMinutes(10)
                do {
                    try { $models = Invoke-RestMethod "$root/v1/models" -TimeoutSec 3; break }
                    catch {
                        if ($server.WaitForExit(500) -or [datetime]::UtcNow -ge $deadline) { throw }
                    }
                } while ($true)
                if ($models.data.id -cnotcontains $request.model) { throw 'Unexpected model at the test port.' }
                $warm = $request + @{ messages = @(@{ role = 'user'; content = 'Reply with the word ready.' }) }
                $null = Invoke-RestMethod "$root/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ($warm | ConvertTo-Json -Depth 8) -TimeoutSec 120
                foreach ($case in $cases) {
                    $id = $case.id
                    $row = [ordered]@{ repeat = $repeat; arm = $arm.name; id = $id; kind = $case.kind }
                    try {
                        (Invoke-WebRequest "$root/metrics" -TimeoutSec 5).Content | Set-Content "$dir/$id-before.prom"
                        $body = $request + @{ messages = @(@{ role = 'user'; content = $case.prompt }) }
                        $timer = [Diagnostics.Stopwatch]::StartNew()
                        try { $reply = Invoke-RestMethod "$root/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 8) -TimeoutSec 900 }
                        finally { $row.elapsed_s = $timer.Elapsed.TotalSeconds }
                        $reply | ConvertTo-Json -Depth 50 | Set-Content "$dir/$id.response.json"
                        (Invoke-WebRequest "$root/metrics" -TimeoutSec 5).Content | Set-Content "$dir/$id-after.prom"
                        $choice = $reply.choices[0]
                        $row.finish_reason = $choice.finish_reason
                        $row.prompt_tokens = $reply.usage.prompt_tokens
                        $row.cached_tokens = $reply.usage.prompt_tokens_details.cached_tokens
                        $row.output_tokens = $reply.usage.completion_tokens
                        $delta = Get-InfernixGroupCounters $dir $id
                        $row.draft_tokens = $delta.draft_tokens
                        $row.accepted_draft_tokens = $delta.accepted_draft_tokens
                        if ($delta.draft_tokens -gt 0) { $row.dflash2_acceptance = $delta.accepted_draft_tokens / $delta.draft_tokens }
                        if ($case.kind -eq 'han') {
                            $row.answer_han = [regex]::Matches([string]$choice.message.content, $hanRegex).Count
                            $row.reasoning_han = [regex]::Matches([string]$choice.message.reasoning_content, $hanRegex).Count
                        }
                    } catch {
                        $row.error = $_.Exception.Message
                        $failed = $true
                    }
                    $row | ConvertTo-Json -Compress | Add-Content "$out/results.jsonl"
                }
            } catch {
                $failed = $true
                @{ repeat = $repeat; arm = $arm.name; error = $_.Exception.Message } |
                    ConvertTo-Json -Compress | Add-Content "$out/errors.jsonl"
            } finally {
                if (!$server.HasExited) { $server.Kill($true) }
                $server.WaitForExit()
                try { $copyOut.GetAwaiter().GetResult(); $copyErr.GetAwaiter().GetResult() }
                finally { $stdout.Dispose(); $stderr.Dispose(); $server.Dispose() }
            }
        }
    }
} finally {
    if ($acquired) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
if (Test-Path "$out/results.jsonl") {
    $grade = @'
import csv, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from qwen4_loop_livecodebench import judge_solution
from evalscope.benchmarks.live_code_bench.extract_utils import extract_code_generation

out = Path(sys.argv[2])
cases = {case["id"]: case for case in json.loads((out / "plan.json").read_text(encoding="utf-8"))["cases"]}
rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
for row in rows:
    if row["kind"] != "coding" or "error" in row:
        continue
    folder = out / f'r{row["repeat"]}-{row["arm"]}'
    response = json.loads((folder / f'{row["id"]}.response.json').read_text(encoding="utf-8"))
    code = extract_code_generation(response["choices"][0]["message"].get("content") or "")
    verdict = (judge_solution(cases[row["id"]]["tests"], code)
               if row["finish_reason"] == "stop" and code.strip()
               else {"passed": False, "judge_code": "incomplete_or_no_code"})
    row["coding_passed"] = verdict["passed"]
    row["judge_code"] = verdict.get("judge_code")
    (folder / f'{row["id"]}.grade.json').write_text(json.dumps(verdict, indent=2), encoding="utf-8")
with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
'@
    & $Python -c $grade $PSScriptRoot $out
    if ($LASTEXITCODE) { throw "Coding grader failed. Raw results retained in $out" }
}
if ($failed) { throw "Matrix had operational failures. Logs retained in $out" }
