# Qwen4 automatic CUDA dispatch

Windows, RTX 4080 SUPER, SM89 build, Qwen4 35B A3B UD-IQ2_XXS.
Same HTTP fixtures and settings as the [previous run](../2026-12-18-qwen4-prepack-vector/README.md).
The automatic run removes all QWEN4_CUDA tuning variables.
Seven requests per length after one warm-up, 64 generated tokens,
tokens divided by median phase duration. No prefix reuse.

| Input | Auto prefill | Manual prefill | Auto decode | Manual decode |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 3413.3 | 3531.0 | 129.0 | 130.9 |
| 1024 | 3792.6 | 3893.5 | 129.3 | 131.4 |
| 1536 | 3969.0 | 4042.1 | 127.0 | 130.6 |

The auto run selected 512 tokens 23 times and 256 once including warm-ups.
A separate graph trace recorded 24 captures and 1320 replays.
All measured texts matched the manual baseline. See [raw timings](results.json).
These sequential runs cannot isolate dispatch overhead from changing GPU load.

The 60-position teacher-forced digest matched the previous MMA reference
with auto enabled. A transient zero-free-memory run failed the MMA expectation
and matched the previous FP32 digest, also confirmed with AUTO=0.
The 128-token MMA threshold and unsupported devices have boundary checks or
runtime guards only. Physical GPU testing covered one card.
