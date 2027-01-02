#Requires -Version 7.3
# Exercise only the artifact that will be distributed, never a build-tree launcher.
param(
    [Parameter(Mandatory)][string]$ZipPath,
    [switch]$TestInference
)

$ErrorActionPreference = 'Stop'
$compact = $env:STEELIX_BENCH_COMPACT -eq '1'
$name = if ($IsWindows) { 'steelix-bench.exe' } else { 'steelix-bench' }
$fixture = [IO.File]::ReadAllBytes((Resolve-Path "$PSScriptRoot/../../tests/fixtures/linear.onnx").Path)
$sandbox = [IO.Directory]::CreateTempSubdirectory('steelix-package-').FullName
$exe = Join-Path $sandbox $name

function Assert-Study([bool]$Condition, [string]$Message) {
    if (!$Condition) { throw "Packaged benchmark failed: $Message" }
}

function Invoke-Benchmark {
    param(
        [string[]]$Options = @(),
        [int]$ExitCode = 0,
        [hashtable]$Variables = @{},
        [string]$InterruptReport
    )
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.WorkingDirectory = $sandbox
    $start.CreateNoWindow = $true
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($option in $Options) { $start.ArgumentList.Add($option) }
    # Keep SDKs, the build environment and the runner's user cache out of the test.
    $start.Environment.Clear()
    foreach ($key in 'SYSTEMROOT','WINDIR','COMSPEC','LANG','LC_ALL') {
        $value = [Environment]::GetEnvironmentVariable($key)
        if ($value) { $start.Environment[$key] = $value }
    }
    foreach ($key in 'HOME','USERPROFILE','TEMP','TMP','TMPDIR') {
        $start.Environment[$key] = $sandbox
    }
    $start.Environment['XDG_CACHE_HOME'] = "$sandbox/cache"
    $start.Environment['XDG_STATE_HOME'] = "$sandbox/state"
    $start.Environment['HTTP_PROXY'] = 'http://127.0.0.1:1'
    $start.Environment['HTTPS_PROXY'] = 'http://127.0.0.1:1'
    # All Unix workers and the probe use absolute paths. Make a missing
    # runtime dependency fail even if the CI host happens to have it.
    $start.Environment['PATH'] = "$sandbox/no-tools"
    if ($IsWindows) {
        $start.Environment['LOCALAPPDATA'] = "$sandbox/cache"
        $start.Environment['APPDATA'] = "$sandbox/state"
        $start.Environment['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    }
    foreach ($key in $Variables.Keys) { $start.Environment[$key] = $Variables[$key] }
    Write-Host "Testing $name $Options"
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $timer = [Diagnostics.Stopwatch]::StartNew()
        if ($InterruptReport) {
            # Kill the real executable after the first timed case. Reading with
            # Delete sharing avoids blocking an atomic replacement on Windows.
            while (!$process.HasExited -and $timer.Elapsed.TotalSeconds -lt 180) {
                if ([IO.File]::Exists($InterruptReport)) {
                    $file = [IO.File]::Open($InterruptReport, 'Open', 'Read', 'ReadWrite, Delete')
                    try {
                        $reader = [IO.StreamReader]::new($file)
                        $checkpoint = $reader.ReadToEnd() | ConvertFrom-Json -AsHashtable
                    } finally { $file.Dispose() }
                    if ($checkpoint.results.Count -gt 0 -and $checkpoint.status -eq 'running') {
                        $process.Kill($true)
                        $process.WaitForExit()
                        return $checkpoint
                    }
                }
                Start-Sleep -Milliseconds 5
            }
            if ($process.HasExited) {
                throw "Exited before interruption ($($process.ExitCode)). $($stderr.GetAwaiter().GetResult())"
            }
            throw 'Timed out before seeing the first completed case in a running report'
        }
        if (!$process.WaitForExit(180000)) { throw "Timed out: $Options" }
        $diagnostic = $stderr.GetAwaiter().GetResult()
        $output = $stdout.GetAwaiter().GetResult()
        Assert-Study ($process.ExitCode -eq $ExitCode) "Exit $($process.ExitCode), expected $ExitCode. $diagnostic $output"
        return $output
    } finally {
        if (!$process.HasExited) { $process.Kill($true); $process.WaitForExit() }
        $process.Dispose()
    }
}

function Request-Study([string[]]$Options, [int]$ExitCode = 0, [hashtable]$Variables = @{}) {
    $text = Invoke-Benchmark -Options ($Options + @('-o','-')) -ExitCode $ExitCode -Variables $Variables
    return ($text | ConvertFrom-Json -AsHashtable)
}

function Read-Study([string]$FileName) {
    return ([IO.File]::ReadAllText((Join-Path $sandbox $FileName)) | ConvertFrom-Json -AsHashtable)
}

function Assert-OutputChecks($Result) {
    foreach ($side in $Result.checks.Keys) {
        $valid = $Result.checks[$side].outputs_valid
        Assert-Study ($valid -is [bool] -and $valid) "Missing or failed output check for $side"
    }
    $digest = $Result.checks['ort-cpu'].fp32_sha256
    Assert-Study ($digest -cmatch '^[0-9a-f]{64}$') 'Missing CPU reference digest'
    if ($Result.Contains('case') -and $Result.case.study -eq 'smoke') {
        # The bundled linear graph returns [10, 12, 14] as little-endian float32.
        Assert-Study ($digest -ceq '289bf7abb2b093ee43e9a1ed503732aedf0c5f1aee25025f3ea8e9bd44ffbcf4') 'Wrong smoke reference digest'
    }
}

function Assert-CaseMetrics($Result, [int]$CounterRuns) {
    Assert-OutputChecks $Result
    Assert-Study ($Result.settings.memory_runs -eq $CounterRuns) 'Wrong memory pass length'
    Assert-Study ($Result.settings.allocation_runs -eq $CounterRuns) 'Wrong allocation pass length'
    foreach ($side in $Result.measurements.Keys) {
        Assert-Study ($Result.checks.Contains($side)) "No output check for measured backend $side"
        $data = $Result.measurements[$side]
        # The mean summarizes trials. The pooled tails instead rank every call.
        $means = @($data.timing | ForEach-Object { ($_.latency_ns | Measure-Object -Average).Average } | Sort-Object)
        $low = [Math]::Floor(($means.Count - 1) / 2)
        $high = [Math]::Floor($means.Count / 2)
        $mean = ($means[$low] + $means[$high]) / 2e6
        $samples = @($data.timing | ForEach-Object { $_.latency_ns } | Sort-Object)
        $expected = @{
            mean_ms = $mean
            pooled_p95_ms = $samples[[Math]::Ceiling($samples.Count * 95 / 100) - 1] / 1e6
            pooled_p99_ms = $samples[[Math]::Ceiling($samples.Count * 99 / 100) - 1] / 1e6
        }
        foreach ($metric in $expected.Keys) {
            $actual = $data.summary[$metric]
            Assert-Study ($null -ne $actual -and [Math]::Abs($actual - $expected[$metric]) -lt 1e-9) "Incorrect $metric for $side"
        }
    }
}

function Test-InterruptedStudy {
    # A different optional ONNX ModelProto.doc_string gives each case its own
    # graph digest while keeping all tensor shapes and expected outputs identical.
    $files = @('first.onnx','second.onnx','third.onnx')
    for ($i = 0; $i -lt $files.Count; $i++) {
        $model = [byte[]]($fixture + @(0x32, 1, (65 + $i)))
        [IO.File]::WriteAllBytes((Join-Path $sandbox $files[$i]), $model)
    }
    $options = @('--onnx') + $files + @('--shape','1','2','--backend','cpu','--trials','8',
        '--runs','5','--warmup','2','--cache','recovery cache','-o','recover.json')
    $path = Join-Path $sandbox 'recover.json'
    $before = Invoke-Benchmark -Options $options -InterruptReport $path
    Assert-Study ($before.results.Count -lt $files.Count) 'Interruption occurred after all cases finished'
    Assert-Study ([IO.File]::Exists("$sandbox/recovery cache/measurements/passes.sqlite")) 'No durable pass store'
    # Resume with exactly the original arguments, without an extra resume flag.
    $null = Invoke-Benchmark -Options $options
    $after = Read-Study 'recover.json'
    Assert-Study ($after.status -eq 'complete' -and $after.results.Count -eq $files.Count) 'Recovery left missing cases'
    foreach ($saved in $before.results) {
        Assert-CaseMetrics $saved 5
        $restored = @($after.results | Where-Object { $_.case.graph -eq $saved.case.graph })
        Assert-Study ($restored.Count -eq 1) 'A resumed case was lost or duplicated'
        Assert-Study ($restored[0].checks['ort-cpu'].fp32_sha256 -ceq $saved.checks['ort-cpu'].fp32_sha256) 'Restart changed the CPU reference'
        $old = $saved.measurements | ConvertTo-Json -Depth 100 -Compress
        $new = $restored[0].measurements | ConvertTo-Json -Depth 100 -Compress
        Assert-Study ($old -ceq $new) 'Restart changed raw timings, worker provenance or resource samples'
    }
    foreach ($result in $after.results) {
        Assert-CaseMetrics $result 5
        foreach ($side in 'ort-cpu','steelix-cpu') {
            $trials = $result.measurements[$side].timing
            Assert-Study ($trials.Count -eq 8 -and $trials[0].latency_ns.Count -eq 5) 'Unexpected trial count'
        }
    }
    $digest = (Get-FileHash -LiteralPath $path).Hash
    $null = Invoke-Benchmark -Options ($options + @('--threads','2')) -ExitCode 2
    Assert-Study ((Get-FileHash -LiteralPath $path).Hash -eq $digest) 'Mismatched settings overwrote the good report'
}

function Test-OfflineStudy {
    $variables = @{ STEELIX_BENCH_URL = "$sandbox/missing"; CUDA_VISIBLE_DEVICES = '-1' }
    if ($IsLinux) {
        $variables.VK_DRIVER_FILES = $variables.VK_ICD_FILENAMES = "$sandbox/missing.json"
    }
    $null = Invoke-Benchmark -Variables $variables
    $report = Read-Study 'steelix-bench.json'
    Assert-Study ($report.status -eq 'complete' -and $report.assets.downloaded_bytes -eq 0) 'Offline smoke study failed'
    Assert-Study (($report.backends -join ',') -eq 'ort-cpu,steelix-cpu') 'Unexpected default backends'
    $case = $report.results[0]
    Assert-Study ($case.case.model -eq 'linear') 'Default graph changed'
    Assert-CaseMetrics $case 2
    foreach ($side in 'ort-cpu','steelix-cpu') {
        Assert-Study ($case.checks[$side].outputs[0].max_abs -eq 0) "Wrong answer from $side"
        $data = $case.measurements[$side]
        Assert-Study ($data.memory -and $data.allocations -and $data.summary.inputs_per_second -gt 0) "Missing $side measurements"
    }
    $null = Invoke-Benchmark -Variables $variables
    $again = Read-Study 'steelix-bench.json'
    Assert-CaseMetrics $again.results[0] 2
    $old = $case.measurements | ConvertTo-Json -Depth 100 -Compress
    $new = $again.results[0].measurements | ConvertTo-Json -Depth 100 -Compress
    Assert-Study ($old -ceq $new) 'Repeated bare launch changed measurements'

    $missing = @('steelix-cuda')
    if (!$IsWindows) { $missing += 'steelix-vulkan' }
    $mixed = @('--backend','cpu') + $missing
    $strict = Request-Study (@('--check') + $mixed) 2 $variables
    Assert-Study ($strict.status -eq 'error' -and $strict.error) 'Missing GPU was silently ignored'
    $none = Request-Study (@('--check','--skip-unavailable','--backend') + $missing) 2 $variables
    Assert-Study ($none.status -eq 'error' -and !$none.backends.Count) 'GPU-only request fell back to CPU'
    $checked = Request-Study (@('--check','--skip-unavailable') + $mixed) 0 $variables
    Assert-Study ($checked.status -eq 'checked_with_skips' -and !$checked.results.Count) 'Invalid device check'
    $study = Request-Study (@('--skip-unavailable') + $mixed) 0 $variables
    Assert-Study ($study.status -eq 'complete_with_skips' -and $study.passes.saved -eq 0) 'Adding a missing GPU repeated CPU work'
    foreach ($result in $checked,$study) {
        Assert-Study (($result.backends -join ',') -eq 'ort-cpu,steelix-cpu') 'Missing CPU backend'
        foreach ($side in $missing) {
            Assert-Study (![string]::IsNullOrWhiteSpace($result.skipped_backends[$side])) "Missing skip reason for $side"
        }
    }
}

function Test-VerifiedMirror {
    $options = @('--study','smoke','--backend','steelix-cpu','--timing-only','--cache','mirror-cache',
        '--trials','1','--runs','1','--warmup','1','--base-url',"$sandbox/mirror")
    $case = (Request-Study ($options + @('--plan'))).cases[0]
    $mirror = [IO.Directory]::CreateDirectory("$sandbox/mirror").FullName
    $feed = Join-Path $mirror $case.feed
    [IO.File]::WriteAllBytes((Join-Path $mirror $case.graph), $fixture)
    [IO.File]::WriteAllText($feed, 'corrupt')
    $absent = Request-Study ($options + @('--check-cache')) 2
    Assert-Study ($absent.assets.missing_count -eq 2 -and !(Test-Path "$sandbox/mirror-cache")) 'Checking a cold cache created files'
    $bad = Request-Study $options 2
    Assert-Study ($bad.status -eq 'error' -and ![IO.File]::Exists("$sandbox/mirror-cache/$($case.feed)")) 'Corrupt mirror input accepted'
    [IO.File]::WriteAllBytes($feed, [Convert]::FromHexString('0000803f00000040'))
    $good = Request-Study $options
    Assert-CaseMetrics $good.results[0] 0
    Assert-Study ($good.assets.downloaded_bytes -gt 0 -and !$good.results[0].measurements['steelix-cpu'].memory) 'Timing-only mirror run failed'
    [IO.Directory]::Move($mirror, "$sandbox/offline")
    $verified = Request-Study ($options + @('--check-cache'))
    Assert-Study ($verified.assets.ready -and $verified.assets.verified -eq 2) 'Cached mirror files did not verify offline'
    $cached = Request-Study $options
    Assert-CaseMetrics $cached.results[0] 0
    Assert-Study ($cached.assets.downloaded_bytes -eq 0 -and $cached.passes.saved -eq 0) 'Verified inputs or passes were not reusable offline'
    [IO.File]::WriteAllText("$sandbox/mirror-cache/$($case.feed)", 'damaged')
    $broken = Request-Study ($options + @('--check-cache')) 2
    Assert-Study ($broken.assets.corrupt_count -eq 1 -and $broken.assets.corrupt[0] -eq $case.feed) 'Cache check missed corrupt input'
}

function Test-VulkanProbe {
    $driver = $env:STEELIX_BENCH_TEST_VULKAN
    $variables = @{ VK_DRIVER_FILES = $driver; VK_ICD_FILENAMES = $driver; XDG_RUNTIME_DIR = $sandbox; CUDA_VISIBLE_DEVICES = '-1' }
    $options = @('--check','--backend','steelix-cuda','steelix-vulkan','--skip-unavailable')
    $rejected = Request-Study $options 2 $variables
    Assert-Study (!$rejected.backends.Count -and $rejected.skipped_backends.Count -eq 2) 'Software Vulkan was not excluded'
    $checked = Request-Study ($options + @('--allow-software','--expect-gpu','llvmpipe')) 0 $variables
    Assert-Study ($checked.status -eq 'checked_with_skips' -and ($checked.backends -join ',') -eq 'steelix-vulkan') 'Vulkan did not run without CUDA'
    $probe = $checked.preflight
    Assert-OutputChecks $probe
    Assert-Study ($probe.adapter.type -eq 'cpu' -and !$probe.different -and $probe.checks['steelix-vulkan'].outputs[0].max_abs -eq 0) 'Software Vulkan result mismatch'
}

try {
    $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $ZipPath).Path)
    try {
        Assert-Study ($zip.Entries.Count -eq 1 -and $zip.Entries[0].FullName -ceq $name) 'Expected one executable at ZIP root'
        $entry = $zip.Entries[0]
        if (!$IsWindows) {
            Assert-Study ((($entry.ExternalAttributes -shr 16) -band 0x1ff) -eq 493) 'Expected executable mode 0755'
        }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $exe)
        if (!$IsWindows) { [IO.File]::SetUnixFileMode($exe, [IO.UnixFileMode]493) }
    } finally { $zip.Dispose() }
    $plan = Request-Study @('--plan','--all')
    Assert-Study ($plan.cases.Count -eq 535) 'Incomplete catalog'
    $expectedFiles = if ($compact) { 439 } else { 529 }
    $applications = if ($compact) { 0 } else { 276 }
    $photos = if ($compact) { 0 } else { 2 }
    Assert-Study (@($plan.cases | Where-Object { $_.app }).Count -eq $applications) 'Wrong application scope'
    Assert-Study (@($plan.cases | Where-Object { $_.photo_feed }).Count -eq $photos) 'Wrong photo check scope'
    Assert-Study ($plan.files.Count -eq $expectedFiles) 'Wrong object count'
    $cold = Request-Study @('--all','--check-cache','--cache','empty') 2
    Assert-Study ($cold.assets.missing_count -eq $expectedFiles -and !(Test-Path "$sandbox/empty")) 'Read-only cache check failed'
    $hub = Request-Study @('--boquilahub','--list')
    Assert-Study ($hub.cases.Count -eq 144) 'BoquilaHub filter ignored'
    $ultra = Request-Study @('--ultralytics','--list')
    Assert-Study ($ultra.cases.Count -eq 330) 'Ultralytics filter ignored'
    Assert-Study ($plan.build.files_sha256.Count -gt 0) 'Missing native payload manifest'
    foreach ($file in $plan.build.files_sha256.Keys) {
        Assert-Study ($file -notmatch 'python|\.py[cd]?$|\.pyz$') "Interpreter dependency in payload: $file"
    }
    if ($env:GITHUB_SHA) { Assert-Study ($plan.build.revision -eq $env:GITHUB_SHA) 'Wrong revision' }
    Assert-Study ([bool]$plan.build.compact -eq $compact) 'Wrong package variant'
    $backend = if ($IsMacOS) { 'steelix-metal' } else { 'steelix-cuda' }
    $single = Request-Study @('--plan','--models','linear','--backend',$backend)
    Assert-Study (($single.backends -join ',') -eq $backend -and $single.cases[0].model -eq 'linear') 'Wrong single-backend plan'
    Assert-Study ([IO.Directory]::GetFileSystemEntries($sandbox).Length -eq 1) 'Planning wrote to the working directory'
    Test-OfflineStudy
    Test-InterruptedStudy
    Test-VerifiedMirror
    if ($env:STEELIX_BENCH_TEST_VULKAN) { Test-VulkanProbe }

    # A sidecar is discovered next to the executable on a bare launch.
    [IO.File]::WriteAllBytes("$sandbox/example.onnx", $fixture)
    $config = @{ onnx='example.onnx'; shape=@(1,2); backend='steelix-cpu'; cache='sidecar-cache';
        trials=1; runs=1; warmup=1; timing_only=$true; output='sidecar.json' }
    [IO.File]::WriteAllText("$sandbox/steelix-bench.config.json", ($config | ConvertTo-Json))
    $null = Invoke-Benchmark
    $study = Read-Study 'sidecar.json'
    Assert-CaseMetrics $study.results[0] 0
    Assert-Study ($study.results[0].case.study -eq 'local' -and ($study.backends -join ',') -eq 'steelix-cpu') 'Wrong sidecar selection'
    if ($TestInference) {
        $hub = Request-Study @('--plan','--group','hub','--batches','2')
        Assert-Study ($hub.cases.Count -eq 36) 'Incorrect Hub selection'
        $subset = Request-Study @('--plan','--study','ultralytics','--models','yolo11n','--batches','4','8')
        Assert-Study (($subset.cases.batch | Sort-Object) -join ',' -eq '4,8') 'Incorrect batch selection'
        if ($IsMacOS) {
            $metal = Request-Study @('--study','smoke','--backend','auto')
            if ($metal.hardware.adapters.Count) {
                Assert-Study ($metal.results[0].throughput_ratios['steelix-metal/ort-metal'] -gt 0) 'Missing Metal pair'
            }
        } else {
            $avx = Request-Study @('--study','smoke','--cpu-isa','avx2')
            Assert-Study ($avx.results[0].checks['steelix-cpu'].cpu_isa -eq 'avx2') 'CPU instruction cap was ignored'
        }
    }
    Write-Host 'The single executable passed the offline, interruption and recovery checks.'
} finally {
    $path = (Resolve-Path -LiteralPath $sandbox).Path
    $temp = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path
    if ([IO.Path]::GetRelativePath($temp, $path) -match '^steelix-package-[a-zA-Z0-9._-]+$') {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
