# CUDA INT32 Odometer Keyspace Search & Benchmark

A single-file CUDA C++ keyspace search and GPU compute benchmark tool. It uses 64-bit prefix batching on the host to avoid 32-bit prefix wraparound across larger keyspaces, while keeping inner-loop character sweeping and 32-bit SWAR comparisons fast across NVIDIA GPU architectures.

---

## Features

- **64-Bit Prefix Batching & Register Odometer:** Passes a 64-bit `base_prefix_idx` per batch so lengths up to `8` (`MAX_PWD_LEN = 8`) do not wrap around at $2^{32}$, while sweeping the final character position inside thread registers.
- **32-Bit SWAR Comparisons:** Packs candidate bytes into two `uint32_t` registers (`lo` and `hi`) and compares them against `__constant__` target values.
- **Asynchronous Execution & Atomic Early Exit:** Uses pinned host memory, CUDA streams, and `atomicCAS` to detect matches and stop early without stalling the GPU pipeline.
- **Live Terminal Dashboard & NVML Telemetry:** Displays an ANSI/UTF-8 progress bar with completion percentage, checked count, elapsed/remaining time, throughput (`Inst`, `Avg`, `Peak`), and NVML hardware metrics (utilization, power draw, temperature, and VRAM usage) with safe fallback when NVML is unavailable.
- **Cross-GPU Normalization Metrics:** Reports sustained and peak `GH/s`, per-SM throughput (`GH/s per SM`), and a normalized score (`1 pt = 1.00 GH/s`).

---

## Architecture Overview

1. **Host Prefix Partitioning:** For password length $L$ and charset size $R$, the host iterates through $R^{L-1}$ prefixes in chunks up to `MAX_BATCH_PREFIXES` (`1,048,576` prefixes per launch), refreshing the terminal UI at roughly 10 Hz.
2. **Prefix Decoding & Packing:** Each CUDA thread computes its prefix index `base_prefix_idx + tid`, extracts prefix characters over the active charset, and packs bytes into `lo` and `hi` (`uint32_t`).
3. **Final-Character Sweep:** Each thread loops over all $R$ characters of the final position, updates the target byte lane, checks for a match against `d_target_lo` and `d_target_hi`, and records the match via `atomicCAS`.

---

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **CUDA Toolkit** (`nvcc` compiler and CUDA Runtime)
- **NVIDIA Management Library (`NVML`)** (`nvml.h` and `libnvidia-ml`, included with standard NVIDIA drivers and CUDA toolkits)
- **Terminal Emulator** supporting ANSI escape sequences and UTF-8 block characters

---

## Build Instructions

Compile using `nvcc` targeting your local GPU architecture (`-arch=native` requires CUDA 11.5+):

```bash
nvcc -O3 -arch=native cuda_keyspace_search.cu -o cuda_keyspace_search -lnvidia-ml

```

### Manual Compute Capability Targets

For older CUDA versions or explicit architecture targeting, pass `-arch=sm_**`:

| Architecture | Example GPUs | Flag |
| --- | --- | --- |
| **Pascal** | GTX 1080, Quadro P1000, Tesla P100 | `-arch=sm_61` |
| **Turing** | RTX 2080 Ti, Tesla T4 | `-arch=sm_75` |
| **Ampere** | RTX 3090, A100 | `-arch=sm_86` / `-arch=sm_80` |
| **Ada Lovelace** | RTX 4090, L40S | `-arch=sm_89` |
| **Hopper** | H100, H200 | `-arch=sm_90` |

*(If `libnvidia-ml` is not in your default linker path, append `-L/usr/local/cuda/lib64/stubs` to the compile command.)*

---

## Usage

```bash
./cuda_keyspace_search [length] [device_id] [custom_target]

```

### Arguments

* `length` *(optional, default: `6`)*: Target password length (`1` to `8`).
* `device_id` *(optional, default: `0`)*: CUDA device index to execute on.
* `custom_target` *(optional)*: Specific target string using characters from the active 74-character charset (`a-z`, `A-Z`, `0-9`, `!@#$%^&*-_+=`). If omitted, a random target is generated at startup.

### Examples

```bash
# Default 6-character random keyspace search on GPU 0 (74^6 = 164,206,490,176 combinations)
./cuda_keyspace_search

# Search 7-character keyspace on GPU 0 (74^7 = 12,151,280,273,024 combinations)
./cuda_keyspace_search 7 0

# Run on GPU 1 with a 6-character random target
./cuda_keyspace_search 6 1

# Deterministic worst-case full-keyspace benchmark (target at final index)
./cuda_keyspace_search 6 0 "======"

```

---

## Sample Output

```text
  ==============================================================================
   CUDA INT32 ODOMETER KEYSPACE SEARCH & BENCHMARK
  ==============================================================================
   Device [0]      : Quadro P1000 (CC 6.1, 4 SMs)
   Kernel Profile  : Pure INT32 Register Odometer + 32-Bit SWAR Compare
   Charset Size (R): 74 characters
   Password Len (L): 6 characters
   Keyspace (R^L)  : 164,206,490,176 combinations
   Target Password : X%&ZuU
  ------------------------------------------------------------------------------
  Progress  :  67.48% |████████████████████████▒░░░░░░░░░░░|
  Checked   : 110,805,123,072 / 164,206,490,176
  Timing    : Elapsed 00:00:02  |  ETA 00:00:01
  Throughput: 42.462 GH/s (Inst) | 43.645 GH/s (Avg) | 43.725 GH/s (Peak)
  Telemetry : Util:  99% | Power:   0 W | Temp: 56 C | VRAM: 111/4096 MB
  ------------------------------------------------------------------------------

  ==============================================================================
   SEARCH & BENCHMARK SUMMARY
  ==============================================================================
   Status              : MATCH FOUND
   Recovered Password  : X%&ZuU (Exact Match)
   Device              : Quadro P1000 (CC 6.1, 4 SMs)
   Candidates Checked  : 110,805,123,072 / 164,206,490,176
   Elapsed Time        : 2.539 seconds
   Sustained Throughput: 43.642 GH/s
   Peak Throughput     : 43.725 GH/s
   Per-SM Scaling      : 10.9105 GH/s per SM
   Benchmark Score     : 43.64 pts (1 pt = 1.00 GH/s)
  ==============================================================================

```

---

## Reference Results

| GPU | Architecture | SMs | Sustained Throughput | Peak Throughput | Per-SM Scaling | Score |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA Quadro P1000** | Pascal (`CC 6.1`) | 4 | `43.642 GH/s` | `43.725 GH/s` | `10.9105 GH/s/SM` | `43.64 pts` |

---

## Disclaimer

This code is provided for educational study, GPU throughput benchmarking, and authorized security testing.
