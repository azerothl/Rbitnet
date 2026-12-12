param(
    [Parameter(Mandatory)][string]$Archive,
    [string]$Model,
    [string]$Tokenizer
)

$ErrorActionPreference = 'Stop'
if ([bool]$Model -ne [bool]$Tokenizer) { throw 'Set both -Model and -Tokenizer for the real GPU smoke.' }
if ($Model) {
    $Model = (Resolve-Path -LiteralPath $Model).Path
    $Tokenizer = (Resolve-Path -LiteralPath $Tokenizer).Path
}
$zip = (Resolve-Path -LiteralPath $Archive).Path
$root = Join-Path (Split-Path -Parent $zip) ('smoke-' + [guid]::NewGuid().ToString('N'))
$install = Join-Path $root 'install'
$cwd = Join-Path $root 'cwd'
New-Item -ItemType Directory -Path $cwd -Force | Out-Null
Expand-Archive -LiteralPath $zip -DestinationPath $install
foreach ($file in @('rbitnet.exe','rbitnet-server.exe','rbitnet-runner.exe','rbitnet-proxy.exe',
                    'compatible_models.json','LICENSE','CUDA.md',
                    'cuda/rbitnet_cuda_quant64.dll','cuda/cublas64_13.dll',
                    'cuda/cublasLt64_13.dll','cuda/NVIDIA-CUDA-LICENSE.txt')) {
    if (-not (Test-Path -LiteralPath (Join-Path $install $file) -PathType Leaf)) { throw "Missing $file" }
}

function Invoke-Inference([string]$Backend, [bool]$RequireCuda) {
    $socket = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $socket.Start()
    $port = $socket.LocalEndpoint.Port
    $socket.Stop()
    $base = "http://127.0.0.1:$port"
    $env:RBITNET_BIND = "127.0.0.1:$port"
    $env:RBITNET_BACKEND = $Backend
    $server = Start-Process -FilePath (Join-Path $install 'rbitnet-server.exe') -WorkingDirectory $cwd `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root "$Backend.log") `
        -RedirectStandardError (Join-Path $root "$Backend.err")
    try {
        $ready = $false
        for ($i = 0; $i -lt 100; ++$i) {
            if ($server.HasExited) { throw "$Backend server exited before readiness" }
            try {
                $response = Invoke-WebRequest -Uri "$base/ready" -TimeoutSec 2
                if ($response.StatusCode -eq 200) { $ready = $true; break }
            } catch { Start-Sleep -Milliseconds 250 }
        }
        if (!$ready) { throw "$Backend archive did not start" }
        $request = @{messages=@(@{role='user'; content='Write a long story about a robot exploring a forest.'});
                     max_tokens=8; temperature=0} | ConvertTo-Json -Depth 4
        $result = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post `
            -ContentType 'application/json' -Body $request -TimeoutSec 60
        if ($result.usage.completion_tokens -lt 1) { throw "$Backend archive did not generate tokens" }
        $metrics = (Invoke-WebRequest -Uri "$base/metrics" -TimeoutSec 10).Content
        $native = [regex]::Match($metrics, '(?m)^rbitnet_core_cuda_graph_replays_total (\d+)')
        $replays = if ($native.Success) { [long]$native.Groups[1].Value } else { 0 }
        if ($RequireCuda -and $replays -eq 0) { throw 'The packaged native CUDA graph did not execute' }
        if (!$RequireCuda -and $replays -ne 0) { throw 'CPU smoke unexpectedly executed the CUDA graph' }
        Write-Host "$Backend archive passed HTTP inference with $replays CUDA graph replays"
    } finally {
        if (!$server.HasExited) { Stop-Process -Id $server.Id; $server.WaitForExit() }
    }
}

$originalPath = $env:PATH
$originalEnv = @(Get-ChildItem Env:RBITNET_*)
Push-Location $cwd
try {
    Get-ChildItem Env:RBITNET_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$PSHOME"
    # Hosted runners have no GPU. Resolve the DLL and its dependencies from the ZIP
    # without using the build host's CUDA Toolkit or starting a CUDA context.
    $cleanPath = $env:PATH
    $cuda = Join-Path $install 'cuda'
    $env:PATH = "$cuda;$cleanPath"
    try {
        $library = [Runtime.InteropServices.NativeLibrary]::Load((Join-Path $cuda 'rbitnet_cuda_quant64.dll'))
        try {
            [void][Runtime.InteropServices.NativeLibrary]::GetExport($library, 'rbitnet_cuda_quant_abi_version')
        } finally { [Runtime.InteropServices.NativeLibrary]::Free($library) }
    } finally { $env:PATH = $cleanPath }
    & (Join-Path $install 'rbitnet.exe') --version
    if ($LASTEXITCODE -ne 0) { throw 'CLI version failed' }
    & (Join-Path $install 'rbitnet-server.exe') --version
    if ($LASTEXITCODE -ne 0) { throw 'Server version failed' }
    if ($Model) {
        $env:RBITNET_MODEL = $Model
        $env:RBITNET_TOKENIZER = $Tokenizer
        $env:RBITNET_MAX_SEQ = '256'
        Invoke-Inference 'cuda' $true
    } else {
        $env:RBITNET_TOY = '1'
    }
    Rename-Item -LiteralPath (Join-Path $install 'cuda/rbitnet_cuda_quant64.dll') -NewName 'rbitnet_cuda_quant64.disabled'
    Invoke-Inference 'cpu' $false
} finally {
    $env:PATH = $originalPath
    Get-ChildItem Env:RBITNET_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
    foreach ($item in $originalEnv) { Set-Item -LiteralPath "Env:$($item.Name)" -Value $item.Value }
    Pop-Location
}
