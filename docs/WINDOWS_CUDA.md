# Windows x64 CUDA archive

Download `rbitnet-server-vX.Y.Z-windows-x86_64-cuda.zip` from
[GitHub Releases](https://github.com/azerothl/Rbitnet/releases) and extract it
into its own directory. Keep the `cuda` directory next to the executables.
The standard Windows installer uses the smaller CPU archive.

## Requirements

- An NVIDIA GPU supported by the native build (SM 7.5 or newer) and a
  CUDA 13.3-compatible NVIDIA driver. Tensor Core prefill has additional
  model and GPU requirements.
- Microsoft Visual C++ x64 Redistributable.

The CUDA Toolkit is only needed to build the package. Drivers, model
weights and tokenizers are separate downloads.

## Run

From the extracted directory, set the paths to a supported model and its
tokenizer, then launch the server.

```powershell
$env:RBITNET_MODEL = 'C:\models\model.gguf'
$env:RBITNET_TOKENIZER = 'C:\models\tokenizer.json'
$env:RBITNET_BACKEND = 'cuda'
.\rbitnet.exe serve
```

Check the server log for the loaded library, missing dependencies or
bundle ABI mismatches. After inference, `/metrics` exposes counters such
as `rbitnet_core_cuda_graph_replays_total` for models that use CUDA graphs.
Set `RBITNET_BACKEND=cpu` to run CPU inference. Developers can override
the native library with `RBITNET_CUDA_QUANT_LIB`.

## Build and test

After compiling the four release binaries, run these commands from the
repository root with PowerShell 7, MSVC and the CUDA 13.3 Toolkit.

```powershell
$archive = 'target/rbitnet-windows-x86_64-cuda.zip'
./scripts/package_windows_cuda.ps1 -BinaryDir target/release -Output $archive
./scripts/smoke_windows_cuda.ps1 -Archive $archive
```

The smoke test checks the package and runs CPU inference without the
native DLL. To test real GPU inference as well, pass `-Model` and
`-Tokenizer` pointing to a local GGUF and tokenizer that support CUDA graphs.

Rbitnet is distributed under the MIT license in `LICENSE`. The bundled
NVIDIA runtime libraries are for use with Rbitnet and are subject to
`cuda/NVIDIA-CUDA-LICENSE.txt`. See the [CUDA 13.3 release notes](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html)
and the [NVIDIA CUDA license](https://docs.nvidia.com/cuda/eula/index.html).
