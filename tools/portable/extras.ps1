# Stage the application checks and the Windows Vulkan variant of Dawn.
#Requires -Version 7.3
param(
    [Parameter(Mandatory)][string]$Payload,
    [Parameter(Mandatory)][string]$Work
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = [IO.Path]::GetFullPath("$PSScriptRoot/../..")
$tools = "$repo/tools"
$app = "$Work/app"
$apps = "$Payload/applications"
$revision = '8dae36952d506a974f9b4def561de247bb23df83'
$suffix = if ($IsWindows) { '.exe' } else { '' }

# Apply the adapter to a second checkout so the stock reference stays intact.
[void][IO.Directory]::CreateDirectory($apps)
git init --quiet "$app/stock"
git -C "$app/stock" config core.autocrlf false
git -C "$app/stock" fetch --depth=1 https://github.com/ultralytics/inference.git $revision
git -C "$app/stock" checkout --detach $revision
git -C "$app/stock" worktree add --detach "$app/adapter" $revision
$relative = [IO.Path]::GetRelativePath("$app/adapter", $repo).Replace('\', '/')
$patch = [IO.File]::ReadAllText("$tools/ultralytics/steelix.patch").Replace("`r`n", "`n")
$patch = $patch.Replace('path = "../../.."', "path = `"$relative`"")
[IO.File]::WriteAllText("$app/adapter.patch", $patch)
git -C "$app/adapter" apply --index --unidiff-zero "$app/adapter.patch"

$target = "$repo/target/portable-applications"
foreach ($name in 'stock', 'adapter') {
    $package = "$app/check-$name"
    [void][IO.Directory]::CreateDirectory($package)
    $relative = [IO.Path]::GetRelativePath($package, $tools).Replace('\', '/')
    $features = if ($name -eq 'adapter') { ', features = ["steelix"]' } else { '' }
    $check = if ($name -eq 'adapter') { '"adapter"' } else { '' }
    $manifest = [IO.File]::ReadAllText("$tools/ultralytics/Cargo.toml.in")
    $manifest = $manifest.Replace('@TOOLS@', $relative).Replace('@APP@', $name)
    $manifest = $manifest.Replace('@ADAPTER@', $features).Replace('@CHECK@', $check)
    [IO.File]::WriteAllText("$package/Cargo.toml", $manifest)
    [IO.File]::Copy("$app/stock/Cargo.lock", "$package/Cargo.lock")
    cargo build --release --manifest-path "$package/Cargo.toml" --target-dir $target
    [IO.File]::Copy("$target/release/ultra-study$suffix", "$apps/$name$suffix")
}
foreach ($file in Get-ChildItem -LiteralPath "$target/release" -File) {
    if ($file.Name -match '\.(dll|dylib|so(\..*)?)$') {
        [IO.File]::Copy($file.FullName, "$apps/$($file.Name)")
    }
}
foreach ($photo in 'bus', 'zidane', 'boats') {
    [IO.File]::Copy("$app/stock/assets/$photo.jpg", "$apps/$photo.jpg")
}

if (!$IsWindows) { return }

# The Windows ONNX Runtime package has Direct3D 12 enabled. Link the same
# workers against Dawn's Vulkan-capable library from the matching upstream
# release. The worker explicitly selects Vulkan for this path.
function Get-DawnFile([string]$Url, [string]$Path, [string]$Sha256) {
    curl.exe --retry 3 -fsSL $Url -o $Path
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Unexpected SHA-256 for $Url"
    }
}

$dawn = "$Payload/dawn"
[void][IO.Directory]::CreateDirectory($dawn)
$revision = '202b044ac73a82216bf1e8e706138bb7aedd3a15'
$release = "Dawn-$revision-windows-latest-Release"
$archive = "$Work/dawn.tar.gz"
Get-DawnFile "https://github.com/google/dawn/releases/download/v20260916.214021/$release.tar.gz" `
    $archive '7bf471e4a04c39025fd5820631fb800e4221c1e85f80bd81acd9db5a0987e643'
Get-DawnFile "https://raw.githubusercontent.com/google/dawn/$revision/LICENSE" `
    "$dawn/LICENSE.dawn" '0493f897193af1796d5054659f45ec7d4c5af648fa67a99f01d30e55cc805abc'
tar.exe -xf $archive --strip-components=2 -C $Work "$release/lib/webgpu_dawn.lib"

$vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'

# Export exactly the C and C++ entry points imported by the packaged workers.
# Linking fails if the pinned library no longer provides any required symbol.
$link = "$env:VCToolsInstallDir/bin/Hostx64/x64/link.exe"
$symbols = foreach ($worker in Get-ChildItem -LiteralPath "$Payload/runners" -Filter 'ort-*.exe' -File) {
    [IO.File]::Copy($worker.FullName, "$dawn/$($worker.Name)")
    foreach ($line in (& $link /dump /imports:webgpu_dawn.dll $worker.FullName)) {
        if ($line -cmatch '^\s+[A-F0-9]+\s+((?:wgpu|\?)\S+)\s*$') { $Matches[1] }
    }
}
if ('wgpuCreateInstance' -notin $symbols) { throw 'Missing Dawn imports in the ONNX Runtime workers' }
$exports = @('EXPORTS') + @($symbols | Sort-Object -CaseSensitive -Unique)
[IO.File]::WriteAllLines("$Work/webgpu_dawn.def", [string[]]$exports, [Text.Encoding]::ASCII)
& $link /nologo /dll /Brepro /opt:ref /opt:icf /machine:x64 "/def:$Work/webgpu_dawn.def" `
    "/out:$dawn/webgpu_dawn.dll" "/implib:$Work/webgpu_dawn_import.lib" `
    "$Work/webgpu_dawn.lib" user32.lib onecore_apiset.lib dxguid.lib
