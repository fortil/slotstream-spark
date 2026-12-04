# familias-precheck: SK-P0 read-only precheck on the AMD target host
Date: 2026-12-02
Model: none (host environment precheck)
Backend: none (read-only host probe)
Capture: db/sources/runs/2026/12/20261202T234420-familias-precheck/ (raw output stays local in .tasky/precheck/familias-precheck-raw.md)
Command: read-only SSH probe (uname, /etc/os-release, nproc, /proc/meminfo, amdgpu sysfs, lspci, vulkaninfo --summary, df -h, python3/torch/triton check, process/service count)

| Field | Measured value |
|---|---|
| Architecture / OS | x86_64, Linux 7.2.14, Fedora Linux 44 (Workstation Edition) |
| CPU threads / NUMA | 32 threads (16 cores, 1 NUMA node, AVX-512 / AVX-512 BF16 / VNNI) |
| GPU | AMD integrated UMA iGPU (gfx1151, PCI 1002:1586, RADV Mesa 26.2.5, `/dev/dri/renderD128` and `/dev/kfd` accessible without root) |
| Memory (total / available) | 124 GiB total (`130,479,112 kB`), 23 GiB available (`24,754,804 kB`) with neighbors active |
| amdgpu memory (VRAM / GTT) | VRAM 1.0 GiB (1.0 GiB used); GTT 124 GiB configured (`amdgpu.gttsize=126976`), 82.8 GiB used, 41.2 GiB free |
| amdgpu hwmon sensors | `power1_average`, `power1_input` (`PPT`), `temp1_input` readable; `pp_dpm_sclk` steps 600 / 1100 / 2600 MHz |
| NVMe storage (`btrfs`) | 1.9 TB total, 475 GB used (26 %), 1.4 TB free |
| Vulkan stack | Present: `vulkaninfo` 1.4.341, RADV Mesa 26.2.5 (Vulkan 1.4.354), `glslc`, `vulkan-headers`, `libvulkan_radeon.so` |
| Host toolchains | `cmake`, `g++`, `pkg-config`, `rustc 1.99.1`, `cargo 1.99.1`, `podman`, `toolbox` |
| Host Python / torch / triton | `python3 3.14.8`; `import torch` fails; `import triton` fails (no venv created yet) |
| Host ROCm stack | Absent on host (no `/opt/rocm*`, `hipcc`, `rocminfo`, `rocm-smi`, `amd-smi`); `/dev/kfd` present |
| Neighbor workloads | 2 active inference servers (82.8 GiB GTT + 15.2 GiB RSS combined) plus 1 thermal guardian and 1 router agent |

Verdict: PASS — x86_64 AMD UMA target verified (Vulkan 1.4.354 ready, 1.4 TB NVMe free, 23 GiB RAM free with 2 active neighbors, no host Triton)
