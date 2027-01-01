#Requires -Version 7.3
param(
    [Parameter(Mandatory)][string]$ReleaseDir,
    [Parameter(Mandatory)][string]$Destination
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$ProgressPreference = 'SilentlyContinue'
if (!$IsWindows -and !$IsLinux) { throw 'CUDA packaging requires Windows or Linux' }
$dest = [IO.Directory]::CreateDirectory($Destination).FullName
$providers = if ($IsWindows) {
    'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll', 'DirectML.dll'
} else {
    'libonnxruntime_providers_shared.so', 'libonnxruntime_providers_cuda.so'
}
foreach ($provider in $providers) {
    Copy-Item -LiteralPath (Join-Path $ReleaseDir $provider) -Destination $dest
}

# NVIDIA publishes the shared libraries in ZIP archives. Pin both x64
# releases (Windows, Linux) and extract only native libraries and notices.
$packages = [ordered]@{
    'nvidia-cuda-nvrtc/13.5.79' = @(
        '2c0103d6359b7e4cc772545e61cc0e0c7eb2cc5c20065bd6439293f20eea969f'
        '6aa9dc4ff34175ec50027965859672e10adeab03aecf8b1cf67ca37b2764b313'
    )
    'nvidia-curand/10.4.5.76' = @(
        '8f74e097b9e3670f5caebf6fe244e89966bbbfb8c1b622da87f0be1b5e9adf1a'
        '7a1dc0a6779b2a2f16822b420f36b2c6b1e67efb9f498af913cd21a8acfda16b'
    )
    'nvidia-cufft/12.5.0.65' = @(
        '4c14de5c90208d5d50c1e2edaa2be6777d9bc7938974a55add94606c0ce20ef7'
        'f56d38bf5c3bd3cb31328384f4070700fd145cce6e62efc3e39f587855cae4bc'
    )
    'nvidia-nvjitlink/13.5.79' = @(
        '999db16f69b485ca0ce1c81fbdd28a308137662d8f6585790ab75b49510c83b8'
        'a5921ccc7a3b110952e60bfac6b4886d296f526d51c07beeef7e51113651dcf0'
    )
    'nvidia-cuda-runtime/13.5.76' = @(
        '424d690b162ede9cfca058fb9f48a195d34cd67a424040a75fceb467b5caf9c8'
        '9b23c3a1cfd00e47ab730c5f74c5ae75521feb803bf4e65b7870e8b6bbff5f13'
    )
    'nvidia-cublas/13.11.0.59' = @(
        'd588500dea1bbb55139862456cfb9d869c984ffd408a28f04351a47f19eec3b0'
        'f174229685d908a1c98313d1ac6c9acb7e5072d6c8c3830c237deb8ea3789ad8'
    )
    'nvidia-cudnn-cu13/9.28.1.4' = @(
        '73d874c6bd8a1c75ca040228f77c4e163efe9bab3b65bd85914e2b7334ac68ee'
        'a54f205b1db1f2895d99f398754db1369816f0569dd459731f925635cf7b65ec'
    )
}
if ($IsWindows -and $env:STEELIX_BENCH_CUDA_LIBS) {
    $local = (Get-Item -LiteralPath $env:STEELIX_BENCH_CUDA_LIBS).FullName
    if ($local -eq $dest) { throw 'CUDA source and staging directories must be distinct' }
    foreach ($pattern in 'cudart64_13.dll', 'cublas*64_13.dll', 'cudnn*64_9.dll') {
        Get-ChildItem -LiteralPath $local -File -Filter $pattern | Copy-Item -Destination $dest
    }
    $packages.Remove('nvidia-cuda-runtime/13.5.76')
    $packages.Remove('nvidia-cublas/13.11.0.59')
    $packages.Remove('nvidia-cudnn-cu13/9.28.1.4')
}

foreach ($package in $packages.Keys) {
    $sha = $packages[$package][[int]$IsLinux]
    $manifest = Invoke-RestMethod -Uri "https://pypi.org/pypi/$package/json" -MaximumRetryCount 3
    $files = @($manifest.urls | Where-Object { $_.digests.sha256 -eq $sha })
    if ($files.Count -ne 1 -or $files[0].url -notmatch '^https://files\.pythonhosted\.org/packages/') {
        throw "Cannot find pinned $package archive"
    }
    Write-Host "Staging $package ($sha)"
    # Keep one compressed archive on disk at a time.
    $tmp = [IO.Path]::GetTempFileName()
    try {
        Invoke-WebRequest -Uri $files[0].url -OutFile $tmp -MaximumRetryCount 3
        if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $sha) {
            throw "Unexpected SHA-256 for $package"
        }
        $archive = [IO.Compression.ZipFile]::OpenRead($tmp)
        try {
            foreach ($entry in $archive.Entries) {
                $name = $entry.Name
                if ($name -match '^(LICENSE|NOTICE|NVIDIA_SLA)') {
                    $name = $package.Split('/')[0] + '-' + $name
                } elseif ($name -notmatch '(\.dll$|\.so\.)') {
                    continue
                }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $dest $name), $true)
            }
        } finally {
            $archive.Dispose()
        }
    } finally {
        Remove-Item -LiteralPath $tmp
    }
}

# ORT and cuDNN load some components dynamically, outside the static import table.
$required = if ($IsWindows) {
    'curand64_10.dll', 'cufft64_12.dll', 'nvJitLink_130_0.dll', 'cublas64_13.dll',
    'cublasLt64_13.dll', 'cudart64_13.dll', 'cudnn64_9.dll', 'cudnn_ops64_9.dll',
    'cudnn_engines_precompiled64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_cnn64_9.dll',
    'cudnn_heuristic64_9.dll', 'nvrtc64*.dll', 'nvrtc-builtins64*.dll'
} else {
    'libcurand.so.10', 'libcublas.so.13', 'libcublasLt.so.13', 'libcudart.so.13',
    'libcufft.so.12', 'libcudnn.so.9', 'libcudnn_ops.so.9', 'libcudnn_engines_precompiled.so.9',
    'libcudnn_graph.so.9', 'libcudnn_cnn.so.9', 'libcudnn_heuristic.so.9', 'libnvrtc.so.13',
    'libnvrtc-builtins.so.*', 'libnvJitLink.so.13'
}
foreach ($pattern in $required) {
    if (!(Get-ChildItem -LiteralPath $dest -Filter $pattern -File)) {
        throw "Missing CUDA dependency $pattern"
    }
}
if ($IsWindows) {
    $finder = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
    $dumpbin = & $finder -latest -products '*' -find 'VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe' |
        Select-Object -First 1
    if (!$dumpbin) { throw 'Missing MSVC dumpbin.exe for CUDA provider verification' }
    $imports = & $dumpbin /nologo /dependents "$dest/onnxruntime_providers_cuda.dll"
    foreach ($line in $imports) {
        $dll = $line.Trim()
        if ($dll -match '^(cu|nvrtc|nvjit|onnxruntime_providers).*\.dll$') {
            Write-Host "ONNX Runtime CUDA imports $dll"
            if (!(Test-Path -LiteralPath "$dest/$dll" -PathType Leaf)) {
                throw "Unresolved ONNX Runtime CUDA dependency $dll"
            }
        }
    }
} else {
    $previous = $env:LD_LIBRARY_PATH
    try {
        $env:LD_LIBRARY_PATH = $dest
        $imports = ldd "$dest/libonnxruntime_providers_cuda.so"
        $imports | Write-Host
        if ($imports | Where-Object { $_ -match 'not found' -and $_ -notmatch '^\s*libcuda\.so\.1\s' }) {
            throw 'Unresolved ONNX Runtime CUDA dependencies'
        }
    } finally {
        $env:LD_LIBRARY_PATH = $previous
    }
}
