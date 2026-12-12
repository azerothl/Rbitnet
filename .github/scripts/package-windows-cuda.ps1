# Shared by the Windows CUDA preview and release jobs on GitHub-hosted runners.
param([Parameter(Mandatory)][string]$Archive)

$ErrorActionPreference = 'Stop'
$installer = Join-Path $env:RUNNER_TEMP 'cuda-13.3-network.exe'
Invoke-WebRequest -Uri 'https://developer.download.nvidia.com/compute/cuda/13.3.0/network_installers/cuda_13.3.0_windows_network.exe' -OutFile $installer
$signature = Get-AuthenticodeSignature -LiteralPath $installer
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=NVIDIA Corporation') {
  throw 'Unexpected CUDA installer signature'
}
$process = Start-Process -FilePath $installer -WindowStyle Hidden -Wait -PassThru `
  -ArgumentList '-s','nvcc_13.3','nvvm_13.3','crt_13.3','cudart_13.3','cublas_13.3','cublas_dev_13.3'
if ($process.ExitCode -notin @(0,3010)) { throw "CUDA installer returned $($process.ExitCode)" }
$toolkit = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA/v13.3'
if (-not (Test-Path -LiteralPath (Join-Path $toolkit 'bin/nvcc.exe'))) { throw 'nvcc is missing' }

./scripts/package_windows_cuda.ps1 -BinaryDir target/release -Output $Archive -CudaPath $toolkit
./scripts/smoke_windows_cuda.ps1 -Archive $Archive
