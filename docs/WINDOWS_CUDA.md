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

## Qwen4 35B A3B

### Automatic profile (v0.3.3)

Use the hybrid backend with a matching server and native CUDA library.
Leave Qwen4 tuning variables unset. For the 40-layer, width-2048 model with
device PLE and all expert layers resident, the server checks the compiled
SM80+ kernel image and available device memory once per batched prompt.
Hardware testing covered a 16 GB RTX 4080 SUPER. The 128-token MMA tier has only been checked at the threshold boundaries.

| Free VRAM | Automatic prefill |
| --- | --- |
| 960 MiB or more | INT8 MMA, 512 tokens |
| 768 to 959 MiB | INT8 MMA, 256 tokens |
| 640 to 767 MiB | INT8 MMA, 128 tokens |
| Below 640 MiB or unavailable | Previous non-MMA defaults |

Activation quantization can change output as memory pressure varies between
requests. Set `RBITNET_QWEN4_CUDA_AUTO=0` to restore the previous defaults.
Manual MMQ, MMA, IQ or grouped expert settings retain manual prefill dispatch.
An explicit chunk size overrides the automatic size. Older libraries without
the profile entry point keep their existing behavior.

Decode graphs are independent. Eligible Qwen4 stacks use them at split
attention positions when the SM80+ image is available and at least 512 MiB
is free before a new capture. Capture refusal uses direct launches.
`RBITNET_QWEN4_CUDA_GRAPHS=0` or `1` overrides this decision. Prefill graphs
remain opt-in. Set `RBITNET_QWEN4_TRACE_CHUNKS=1` and
`RBITNET_QWEN4_TRACE_GRAPHS=1` for diagnostic output.

### Manual profile

To pin the settings used in v0.3.2, open PowerShell in the extracted CUDA archive and set
`RBITNET_MODEL` to the first GGUF shard and `RBITNET_TOKENIZER` to tokenizer.json.
The following optional profile was tested on a 16 GB RTX 4080 SUPER with
UD-IQ2_XXS. Quantizing activations can change generated text. Start a fresh
PowerShell session for the default settings.

```powershell
$env:RBITNET_BACKEND = 'hybrid'
$env:RBITNET_MAX_SEQ = '2048'
$env:RBITNET_MAX_CONCURRENT = '1'
$env:RBITNET_QWEN4_CUDA_CHUNK_TOKENS = '512'
$env:RBITNET_QWEN4_CUDA_MMQ = '1'
$env:RBITNET_QWEN4_CUDA_MMQ_TILE = '16'
$env:RBITNET_QWEN4_CUDA_MMQ_SHARED = '0'
$env:RBITNET_QWEN4_CUDA_DENSE_MMA = '1'
$env:RBITNET_QWEN4_CUDA_EXPERT_MMA = '1'
$env:RBITNET_QWEN4_CUDA_MMA_TILE = '32'
$env:RBITNET_QWEN4_CUDA_IQ_PIPELINE = '1'
$env:RBITNET_QWEN4_CUDA_IQ_PREPACK = '0'
$env:RBITNET_QWEN4_CUDA_GRAPHS = '1'
$env:RBITNET_QWEN4_CUDA_PREFILL_GRAPHS = '0'
.\rbitnet-server.exe
```

This enables graph replay for generation. The measured configuration leaves
prefill graphs and additional load-time IQ storage disabled. Reduce the chunk
size to 256 or 128 if GPU memory is tight. See the
[benchmark report](https://github.com/azerothl/Rbitnet/blob/v0.3.3/docs/benchmarks/2026-12-18-qwen4-prepack-vector/README.md).
