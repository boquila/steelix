# Package from a clean checkout with PowerShell 7.3+, Rustup and Python 3.12.
# Windows also needs Visual Studio C++ tools. macOS needs Xcode.
#Requires -Version 7.3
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
& $python -m venv target/packaging
$env:PATH = "$PWD/target/packaging/$bin" + [IO.Path]::PathSeparator + $env:PATH
python -m pip install numpy==2.4.6 certifi psutil==7.2.2 pyinstaller==6.22.3
python tools/portable/native.py runners
if ($IsMacOS) {
    $env:MACOSX_DEPLOYMENT_TARGET = '13.4'
    $env:RUSTFLAGS = "-C link-arg=$(xcrun clang -print-resource-dir)/lib/darwin/libclang_rt.osx.a"
}
python tools/portable/native.py applications
if ($IsWindows) {
    $vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    $env:CC = $env:CXX = 'cl'
    python -m pip install jinja2 ninja
    python tools/portable/native.py dawn
}
python tools/portable/policy_tests.py
python tools/portable/package.py
python tools/portable/integration.py
