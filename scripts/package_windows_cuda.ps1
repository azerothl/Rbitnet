# Build a portable Windows x64 CUDA archive from release binaries and CUDA 13.3.
param(
    [Parameter(Mandatory)][string]$BinaryDir,
    [Parameter(Mandatory)][string]$Output,
    [string]$CudaPath = $env:CUDA_PATH
)

$ErrorActionPreference = 'Stop'
if (-not $CudaPath) { throw 'Set CUDA_PATH to the CUDA 13.3 Toolkit directory.' }
$cuda = (Resolve-Path -LiteralPath $CudaPath).Path
$bin = (Resolve-Path -LiteralPath $BinaryDir).Path
$root = Split-Path -Parent $PSScriptRoot
$archive = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $archive) { throw "Archive already exists: $archive" }
$parent = Split-Path -Parent $archive
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$build = Join-Path $parent "cuda-build-$PID"
$env:CUDA_PATH = $cuda
$env:PATH = (Join-Path $cuda 'bin') + ';' + $env:PATH
& (Join-Path $PSScriptRoot 'build_cuda_quant.ps1') -OutDir $build
if ($LASTEXITCODE -ne 0) { throw 'CUDA kernel build failed' }

$runtime = Join-Path $cuda 'bin/x64'
if (-not (Test-Path -LiteralPath $runtime)) { $runtime = Join-Path $cuda 'bin' }
$files = [ordered]@{
    'rbitnet.exe' = Join-Path $bin 'rbitnet.exe'
    'rbitnet-server.exe' = Join-Path $bin 'rbitnet-server.exe'
    'rbitnet-runner.exe' = Join-Path $bin 'rbitnet-runner.exe'
    'rbitnet-proxy.exe' = Join-Path $bin 'rbitnet-proxy.exe'
    'compatible_models.json' = Join-Path $root 'data/compatible_models.json'
    'CUDA.md' = Join-Path $root 'docs/WINDOWS_CUDA.md'
    'LICENSE' = Join-Path $root 'LICENSE'
    'cuda/rbitnet_cuda_quant64.dll' = Join-Path $build 'rbitnet_cuda_quant64.dll'
    'cuda/cublas64_13.dll' = Join-Path $runtime 'cublas64_13.dll'
    'cuda/cublasLt64_13.dll' = Join-Path $runtime 'cublasLt64_13.dll'
    'cuda/NVIDIA-CUDA-LICENSE.txt' = Join-Path $cuda 'LICENSE'
}
foreach ($file in $files.Values) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing package file: $file" }
}

$pending = "$archive.$PID.tmp"
try {
    $zip = [IO.Compression.ZipFile]::Open($pending, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($entry in $files.GetEnumerator()) {
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, $entry.Value, $entry.Key, [IO.Compression.CompressionLevel]::Fastest
            ) | Out-Null
        }
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $pending -Destination $archive
} finally {
    if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
}
Get-FileHash -LiteralPath $archive -Algorithm SHA256
