# Package from a clean checkout with PowerShell 7.3+ and Rustup.
# Windows also needs Visual Studio C++ tools. macOS needs Xcode.
#Requires -Version 7.3
param([switch]$TestInference)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location "$PSScriptRoot/../.."
$root = $PWD.Path
$env:RUSTUP_TOOLCHAIN = '1.100.0'
$env:CARGO_INCREMENTAL = '0'
rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal --no-self-update

$compact = $env:STEELIX_BENCH_COMPACT -eq '1'
$platform = if ($IsWindows) { 'windows-x64' } elseif ($IsMacOS) { 'macos-arm64' } else { 'linux-x64' }
if ($compact) { $platform += '-compact' }
$suffix = if ($IsWindows) { '.exe' } else { '' }
$binary = "steelix-bench$suffix"
$dist = "$root/.steelix-local/portable-dist"
$launcher = @('--locked', '--manifest-path', 'tools/portable/Cargo.toml', '--target-dir', 'target/portable-launcher')

if ($IsWindows) {
    # Preserve the worker identities across launcher-only changes.
    $env:RUSTFLAGS = '-C link-arg=/Brepro'
    $vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
    $versions = & $vswhere -products '*' -find 'VC\Tools\MSVC\*\bin\Hostx64\x64\clang_rt.asan_dynamic-x86_64.dll'
    foreach ($dll in ($versions | Sort-Object -Descending)) {
        $lib = Join-Path (Get-Item -LiteralPath $dll).Directory.Parent.Parent.Parent.FullName 'lib/x64'
        if (Test-Path -LiteralPath "$lib/clang_rt.asan_dynamic-x86_64.lib") {
            $env:STEELIX_ASAN_LIB = $lib
            break
        }
    }
}

# The CUDA and WebGPU distributions ship different ONNX Runtime libraries.
# Build each in its own Cargo directory and keep each worker next to its DLLs.
function Build-BenchmarkWorkers([string]$Provider, [string]$Destination) {
    $target = [IO.Path]::GetFullPath("$root/target/portable-$Provider")
    $manifest = [IO.Path]::GetFullPath("$root/tools/benchmark/Cargo.toml")
    $runtimes = @('ort')
    $features = @("ort-$Provider")
    if ($Provider -eq 'webgpu') {
        $runtimes += 'steelix'
        if (!$IsMacOS) { $features += 'cuda' }
    }
    $bins = foreach ($runtime in $runtimes) { '--bin'; "$runtime-bench" }
    $modes = @('allocations', 'timing')
    if ($IsWindows -and $env:STEELIX_ASAN_LIB) { $modes = @('heap') + $modes }
    [void][IO.Directory]::CreateDirectory($Destination)
    foreach ($mode in $modes) {
        $flags = $features
        if ($mode -ne 'timing') { $flags += $mode }
        cargo build --release --locked --no-default-features `
            --manifest-path $manifest --target-dir $target --features ($flags -join ',') @bins
        foreach ($runtime in $runtimes) {
            [IO.File]::Copy("$target/release/$runtime-bench$suffix", "$Destination/$runtime-$mode$suffix")
        }
    }
    if ($Provider -eq 'webgpu') {
        # Dereference the symlinks Cargo creates to the ORT download cache.
        foreach ($file in Get-ChildItem -LiteralPath "$target/release" -File) {
            if ($file.Name -match '\.(dll|dylib|so(\..*)?)$') {
                [IO.File]::Copy($file.FullName, "$Destination/$($file.Name)")
            }
        }
    }
}

function Set-MacWorkerPaths([string]$Folder) {
    $libraries = @(Get-ChildItem -LiteralPath $Folder -File -Filter '*.dylib' | Select-Object -ExpandProperty Name)
    foreach ($file in Get-ChildItem -LiteralPath $Folder -File) {
        if ($file.Extension -notin @('', '.dylib')) { continue }
        $linked = otool -L $file.FullName
        foreach ($line in ($linked | Select-Object -Skip 1)) {
            $path = ($line -split ' \(compatibility version')[0].Trim()
            $name = [IO.Path]::GetFileName($path)
            if ($name -in $libraries -and $file.Name -ne $name -and $path -ne "@loader_path/$name") {
                install_name_tool -change $path "@loader_path/$name" $file.FullName
            }
        }
        codesign --force --sign - $file.FullName
    }
}

function Write-BenchmarkZip([string]$File, [string]$Destination) {
    # The payload is already compressed. Stream it so the full CUDA build
    # never needs to fit in memory as a byte array.
    $zip = [IO.Compression.ZipFile]::Open($Destination, [IO.Compression.ZipArchiveMode]::Create)
    try {
        $entry = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $zip, $File, [IO.Path]::GetFileName($File), [IO.Compression.CompressionLevel]::NoCompression)
        $entry.ExternalAttributes = 0x81ed0000 # regular file, Unix mode 0755
    } finally {
        $zip.Dispose()
    }
}

$env:STEELIX_BENCH_PAYLOAD = $null
cargo test @launcher

$staging = [IO.Directory]::CreateDirectory("$root/.steelix-local/portable-work").FullName
$run = "native-$([guid]::NewGuid().ToString('N'))"
$work = Join-Path $staging $run
$payload = "$work/payload"
[void][IO.Directory]::CreateDirectory($payload)
[void][IO.Directory]::CreateDirectory($dist)
$env:ORT_CUDA_VERSION = '13'
Build-BenchmarkWorkers 'webgpu' "$payload/runners"
Copy-Item -LiteralPath "$root/tests/fixtures/linear.onnx" -Destination $payload

if (!$compact -and !$IsMacOS) {
    Build-BenchmarkWorkers 'cuda' "$payload/cuda"
    & "$PSScriptRoot/cuda.ps1" -ReleaseDir "$root/target/portable-cuda/release" -Destination "$payload/cuda"
}
if (!$compact) {
    $flagsBeforeExtras = $env:RUSTFLAGS
    if ($IsMacOS) {
        $env:MACOSX_DEPLOYMENT_TARGET = '13.4'
        $env:RUSTFLAGS = "-C link-arg=$(xcrun clang -print-resource-dir)/lib/darwin/libclang_rt.osx.a"
    }
    & "$PSScriptRoot/extras.ps1" -Payload $payload -Work $work
    $env:RUSTFLAGS = $flagsBeforeExtras
}

if ($IsWindows) {
    $crt = Get-ChildItem -Directory "$env:ProgramFiles/Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT" |
        Sort-Object { [Version]$_.Parent.Parent.Name } -Descending | Select-Object -First 1
    if (!$crt) { throw 'Missing Visual Studio x64 redistributable DLLs' }
    foreach ($folder in Get-ChildItem -LiteralPath $payload -Directory) {
        Get-ChildItem -LiteralPath $crt.FullName -File -Filter '*.dll' | Copy-Item -Destination $folder.FullName
    }
} elseif ($IsMacOS) {
    if (!(Test-Path -LiteralPath "$payload/runners/libwebgpu_dawn.dylib")) { throw 'Missing Dawn Metal library' }
    Set-MacWorkerPaths "$payload/runners"
    if (!$compact) { Set-MacWorkerPaths "$payload/applications" }
}

$env:STEELIX_BENCH_PAYLOAD = $payload
$env:STEELIX_BENCH_REVISION = git rev-parse --verify HEAD
$env:STEELIX_BENCH_COMPACT = if ($compact) { '1' } else { '0' }
cargo build --release @launcher --bin steelix-bench
$env:STEELIX_BENCH_PAYLOAD = $null
$executable = "$work/$binary"
[IO.File]::Copy("$root/target/portable-launcher/release/$binary", $executable)
if ($IsMacOS) {
    # macOS embeds the payload before linking so the signature covers it.
    codesign --force --sign - $executable
} else {
    $target = [IO.File]::Open($executable, [IO.FileMode]::Append)
    try {
        $source = [IO.File]::OpenRead("$work/payload.tar.zst")
        try { $source.CopyTo($target) } finally { $source.Dispose() }
    } finally {
        $target.Dispose()
    }
}

$zipName = "steelix-bench-$platform.zip"
$candidate = "$dist/$run.zip"
Write-BenchmarkZip $executable $candidate
# Make space for the integration test to unpack the full CUDA distribution.
# Only remove the unique stage created by this invocation.
$stage = Get-Item -LiteralPath $work
if ($stage.Parent.FullName -ne $staging -or $stage.Name -ne $run -or $stage.LinkType) {
    throw "Unexpected package staging directory: $work"
}
Remove-Item -LiteralPath $stage.FullName -Recurse -Force
& "$PSScriptRoot/integration.ps1" -ZipPath $candidate -TestInference:$TestInference
[IO.File]::Move($candidate, "$dist/$zipName", $true)
Write-Host "Verified $dist/$zipName"
