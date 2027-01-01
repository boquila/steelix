# Package from a clean checkout with PowerShell 7.3+, Rustup and Python 3.12.
# Windows also needs Visual Studio C++ tools. macOS needs Xcode.
#Requires -Version 7.3
param([switch]$TestInference)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location "$PSScriptRoot/../.."
$env:RUSTUP_TOOLCHAIN = '1.100.0'
$env:CARGO_INCREMENTAL = '0'
rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal --no-self-update

$bin = if ($IsWindows) { 'Scripts' } else { 'bin' }
$python = if ($IsWindows) { 'python' } else { 'python3.12' }
if ($env:RUNNER_TOOL_CACHE) {
    $arch = $env:RUNNER_ARCH.ToLowerInvariant()
    $exe = if ($IsWindows) { 'python.exe' } else { 'bin/python3' }
    $python = (Resolve-Path "$env:RUNNER_TOOL_CACHE/Python/3.12.*/$arch/$exe" | Select-Object -Last 1).Path
}
& $python -m venv .steelix-local/portable-venv
$env:PATH = "$PWD/.steelix-local/portable-venv/$bin" + [IO.Path]::PathSeparator + $env:PATH
python -m pip install numpy==2.4.6 certifi psutil==7.2.2 pyinstaller==6.22.3
python -m unittest discover -s tools/portable -p '*_tests.py' -v
if ($IsWindows) {
    # Keep PE timestamps deterministic for unchanged native workers.
    $env:RUSTFLAGS = '-C link-arg=/Brepro'
}
python tools/portable/native.py runners
$compact = $env:STEELIX_BENCH_COMPACT -eq '1'
if (!$IsMacOS -and !$compact) {
    # Only the packaging machine needs pip. The executable carries the
    # provider, CUDA runtime, cuBLAS and cuDNN next to its CUDA workers.
    $packages = @('nvidia-cuda-nvrtc==13.5.79', 'nvidia-curand==10.4.5.76',
                  'nvidia-cufft==12.5.0.65', 'nvidia-nvjitlink==13.5.79')
    if (!$IsWindows -or !$env:STEELIX_BENCH_CUDA_LIBS) {
        $packages += @('nvidia-cuda-runtime==13.5.76', 'nvidia-cublas==13.11.0.59', 'nvidia-cudnn-cu13==9.28.1.4')
    }
    python -m pip install --no-deps --only-binary=:all: --no-cache-dir @packages
    python tools/portable/native.py cuda
}
if ($IsMacOS) {
    $env:MACOSX_DEPLOYMENT_TARGET = '13.4'
    $env:RUSTFLAGS = "-C link-arg=$(xcrun clang -print-resource-dir)/lib/darwin/libclang_rt.osx.a"
}
if (!$compact) {
    python tools/portable/native.py applications
}
if ($IsWindows -and !$compact) {
    $vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    $env:CC = $env:CXX = 'cl'
    python -m pip install jinja2 ninja
    python tools/portable/native.py dawn
}
python tools/portable/package.py
if ($TestInference) {
    python tools/portable/integration.py
} else {
    python tools/portable/integration.py Distribution.test_scopes Distribution.test_standalone `
        Distribution.test_offline_launch_resume_and_skips Distribution.test_mirror `
        Distribution.test_vulkan_without_cuda
}
