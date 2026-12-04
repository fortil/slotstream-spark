# f0-sk-v0: SK-V0 Vulkan capabilities and Gate P1 on the AMD target host
Date: 2026-12-02
Model: none (device capabilities probe)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Capture: db/sources/runs/2026/12/20261202T234530-f0-sk-v0/ (raw output stays local in .tasky/precheck/sk-v0-raw.md and sk-vk-f0-raw.md)
Command: `vulkaninfo` GPU0 feature/limit extraction + `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` probe

| Capability / Limit | Measured value | Gate P1 requirement |
|---|---|---|
| Vulkan API / driver | Vulkan 1.4.354, RADV Mesa 26.2.5 (conformance 1.4.5.3) | Vulkan >= 1.2 |
| `bufferDeviceAddress` | `true` (`VK_KHR_buffer_device_address`, `VK_EXT_buffer_device_address`) | Required (Gate P1) |
| `maxComputeSharedMemorySize` | 65,536 B (64 KiB) | Recorded (clears 48 KiB risk R3) |
| `subgroupSize` | 64 (`VK_EXT_subgroup_size_control` present) | Recorded |
| `maxStorageBufferRange` / `maxBufferSize` | 4 GiB (`0xfffffffc`) | >= 1 GiB pool chunks |
| `timelineSemaphore` | `true` (`VK_KHR_timeline_semaphore` rev 2) | Recorded |
| `shaderBufferInt64Atomics` / `shaderSharedInt64Atomics` | `true` / `true` | Recorded |
| `shaderFloat16` / `shaderInt8` / 16-bit & 8-bit storage | All `true` | Recorded |
| `VK_KHR_shader_bfloat16` | Not advertised (decoded via `uint16_t` shift in fp32) | Informational |
| External memory / budget | `VK_EXT_external_memory_host`, `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_EXT_memory_budget` | Recorded |
| `VK_KHR_cooperative_matrix` | `true`, 14 configs of `16x16x16` (`f16->f32`, `f16->f16`, `u8/i8->u32/i32`, scope subgroup) | Informational (F5c) |
| Memory heaps | Heap 0 (host): 41.67 GiB (13.73 GiB budget); Heap 1 (`DEVICE_LOCAL`): 83.33 GiB (27.45 GiB budget) | UMA host-visible pools |
| Key memory types | `mt[3]`/`[4]`: `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`; `mt[5]`/`[6]`: `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` | Zero-copy UMA |

Verdict: PASS — Gate P1 passed (Vulkan 1.4.354 on RADV 26.2.5 with BDA, 64 KiB LDS, int64 atomics, timeline semaphores and 14 coopmat configs)
