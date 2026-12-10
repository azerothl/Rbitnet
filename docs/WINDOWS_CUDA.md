# Windows x64 CUDA candidate

Extract the CUDA candidate ZIP into its own directory. Keep the `cuda`
directory next to the executables. The bundled kernels and cuBLAS work with
a CUDA 13.3-compatible NVIDIA driver and the Microsoft Visual C++ x64
Redistributable. The candidate targets NVIDIA GPUs supported by the native
build (SM 7.5 and newer). Tensor Core prefill has additional model and GPU
requirements.

The CUDA Toolkit is required to build the candidate. Running it requires
the driver and redistributable only. The driver is installed separately.
The CUDA candidate is a Windows x64 validation artifact. The existing
Linux and macOS release archives retain their current layout.

Use the normal Rbitnet model catalog or set `RBITNET_MODEL` and
`RBITNET_TOKENIZER` to local files. Then run `rbitnet serve` with
`RBITNET_BACKEND=cuda`. `/metrics` exposes native execution counters such
as `rbitnet_core_cuda_graph_replays_total`. The startup log identifies the
loaded library and reports any missing dependencies or bundle ABI mismatch.
An explicit `RBITNET_CUDA_QUANT_LIB` remains available for developer builds.
Set `RBITNET_BACKEND=cpu` to run CPU inference on systems without CUDA.

Build the candidate after compiling the four release binaries.

```powershell
./scripts/package_windows_cuda.ps1 -BinaryDir target/release -Output target/rbitnet-windows-x86_64-cuda.zip
```

The archive includes the NVIDIA CUDA Toolkit license alongside its runtime
libraries. See the [CUDA 13.3 release notes](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html)
and the [NVIDIA CUDA license](https://docs.nvidia.com/cuda/eula/index.html).
