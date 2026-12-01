function Invoke-SpeedSession {
    $repo = (Resolve-Path "$PSScriptRoot/../..").Path
    $sessionName = $Profile + '-speed-' + [guid]::NewGuid().ToString('N')
    $storage = Join-Path ([IO.Path]::GetTempPath()) $sessionName
    $ContainerName = if ($fastq) { 'infernix-n1x-fastq-mtp' } else { 'infernix-n1x-hc4-256k' }
    $image = 'infernix:n1x'

    # Both repository launchers and matrix inspection inherit this session.
    function wslc { & wslc.exe --session $sessionName @args }

    $launcher = "$repo/tools/run_wslc_hc4_dflash2.ps1"
    $launchOptions = @{ Name = $ContainerName; Image = $image }
    $ngramOptions = @{ Image = $image }
    $launchOptions.KvCapacity = 1048576
    if (!$fastq -and $Concurrency -contains 8) { $launchOptions.MaxConcurrency = 8 }
    if ($fastq) {
        if (!$FastQModelPath -or !$FastQNgramPath) { throw 'Supply -FastQModelPath and -FastQNgramPath to provision FastQ.' }
        $launcher = "$repo/tools/run_wslc_fastq_mtp.ps1"
        $launchOptions.ModelPath = $FastQModelPath
        $launchOptions.ExactDraftExperts = $ExactDraftExperts
        $launchOptions.NgramVolume = 'infernix-fastq-ple'
        $ngramOptions.NgramVolume = $launchOptions.NgramVolume
        $ngramOptions.NgramPath = $FastQNgramPath
    }
    & $launcher @launchOptions -PrintOnly | Out-Null
    & "$repo/tools/prepare_wslc_hc4_ngram.ps1" @ngramOptions -PrintOnly | Out-Null
    $null = New-Item -ItemType Directory -Path $storage
    $info = [Diagnostics.ProcessStartInfo]::new('dotnet')
    $info.UseShellExecute = $false
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $memoryMiB = [math]::Floor((Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize / 2048)
    foreach ($arg in @('run','--file',"$PSScriptRoot/SpeedSession.cs",'--',$sessionName,$storage,"$memoryMiB")) {
        $info.ArgumentList.Add($arg)
    }
    try {
        $owner = [Diagnostics.Process]::Start($info)
        do {
            $line = $owner.StandardOutput.ReadLine()
            if ($null -eq $line) { throw "WSLC session startup failed for $storage" }
            if ($line -ne 'READY') { Write-Host $line }
        } until ($line -eq 'READY')
        Write-Host "Provisioning $Profile in disposable session $sessionName (storage: $storage)"
        @{session=$sessionName; storage=$storage} | ConvertTo-Json | Set-Content "$out/session.json"
        if ($ImageArchive) {
            $archivePath = (Get-Item -LiteralPath $ImageArchive -ErrorAction Stop).FullName
            wslc load -i $archivePath 2>&1 | Tee-Object "$out/image-load.log"
            if ($LASTEXITCODE) { throw "HC4 image load failed. See $out/image-load.log" }
        } else {
            wslc build -f "$repo/Dockerfile.n1x" -t $image $repo 2>&1 | Tee-Object "$out/build.log"
            if ($LASTEXITCODE) { throw "HC4 image build failed. See $out/build.log" }
        }
        $metadata = wslc image inspect $image -f json
        if ($LASTEXITCODE) { throw "Could not inspect the staged $image image." }
        Assert-Cuda135Image (($metadata | ConvertFrom-Json)[0].Config)
        & "$repo/tools/prepare_wslc_hc4_ngram.ps1" @ngramOptions
        Assert-ExclusiveLocalEndpoint
        & $launcher @launchOptions
        $launched = $true
        $deadline = [datetime]::UtcNow.AddMinutes(20)
        do {
            $inspection = wslc inspect $ContainerName -f json
            if ($LASTEXITCODE -or !(($inspection | ConvertFrom-Json)[0].State.Running)) { throw 'HC4 exited during startup.' }
            try { $models = Invoke-RestMethod "$Root/v1/models" -TimeoutSec 5; break }
            catch {
                if ([datetime]::UtcNow -ge $deadline) { throw }
                if ($owner.WaitForExit(1000)) { throw 'WSLC session exited during startup.' }
            }
        } while ($true)
        if ($models.data.id -cnotcontains $model) { throw "Unexpected model at $Root" }
        Invoke-SpeedMatrix
    } finally {
        if ($owner) {
            try {
                if ($launched -and !$owner.HasExited) { wslc logs $ContainerName 2>&1 | Out-File "$out/server.log" }
            } finally {
                $vm = Get-Process -Name "vmmem$sessionName" -ErrorAction SilentlyContinue
                if (!$owner.HasExited) { $owner.StandardInput.Close() }
                $owner.WaitForExit()
                $owner.Dispose()
            }
        }
        if ($vm -and !$vm.WaitForExit(120000)) { throw "WSLC still holds the benchmark disk at $storage" }
        # Remove only known files inside this invocation's newly created directory.
        foreach ($filename in 'storage.vhdx','swap.vhdx') {
            $disk = Join-Path $storage $filename
            if (Test-Path -LiteralPath $disk) {
                $watcher = [IO.FileSystemWatcher]::new($storage, $filename)
                try {
                    $limit = [datetime]::UtcNow.AddMinutes(2)
                    do {
                        try { [IO.File]::Delete($disk); break }
                        catch [IO.IOException] {
                            $remaining = [int]($limit - [datetime]::UtcNow).TotalMilliseconds
                            if ($remaining -le 0 -or ($_.Exception.GetBaseException().HResult -band 0xffff) -ne 32) { throw }
                            $null = $watcher.WaitForChanged([IO.WatcherChangeTypes]::All, $remaining)
                        }
                    } while ($true)
                } finally { $watcher.Dispose() }
            }
        }
        [IO.Directory]::Delete($storage)
        Write-Host "Released benchmark VHDX. Results at $out"
    }
}
