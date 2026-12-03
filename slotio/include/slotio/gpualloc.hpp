// Driver-API shim: the cu* names slotio uses, resolved per backend at runtime. No CUDA toolkit at build time.
// Backends (SLOTIO_BACKEND env, default "cpu"; SLOTIO_HIP_LIB overrides the HIP library name):
//   cuda: dlopen libcuda.so.1 -> the real driver calls (Spark behavior bit-for-bit).
//   hip:  dlopen libamdhip64.so.{7,6,} -> HIP runtime; the VMM-NUMA memory kind becomes mmap/mremap into a
//         reserved window + hipHostRegister (the SK-A2-proven mechanism).
//   cpu:  plain host memory, device pointer = host VA; runs the ctest suite on any machine.
// Semantics: HostAlloc = pinned/mapped/portable; VmmHostNuma = reserved window with RW chunks; streams are
// the callers' own handles (cuda/hip forward, cpu writes host memory and spins on it).
#pragma once
#include <cstddef>
#include <cstdint>

using CUresult = int;
using CUdeviceptr = unsigned long long;
using CUdevice = int;
using CUcontext = void*;
using CUstream = void*;
using CUmemGenericAllocationHandle = unsigned long long;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned CU_MEMHOSTALLOC_PORTABLE = 0x01;
constexpr unsigned CU_MEMHOSTALLOC_DEVICEMAP = 0x02;
constexpr unsigned CU_MEM_ALLOCATION_TYPE_PINNED = 1;
constexpr unsigned CU_MEM_LOCATION_TYPE_DEVICE = 0;
constexpr unsigned CU_MEM_LOCATION_TYPE_HOST_NUMA = 5;
constexpr unsigned CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0;
constexpr unsigned CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3;

struct CUmemLocation {
  unsigned type;
  int id;
};

// Field order and layout match cuda.h up to `reserved` so the cuda backend can forward the struct to the
// real driver unchanged; the trailing block is padding so the driver never reads past a valid allocation.
struct CUmemAllocationProp {
  unsigned type;
  CUmemLocation location;
  unsigned long long reserved[2];
  unsigned long long pad[8];
};

struct CUmemAccessDesc {
  CUmemLocation location;
  unsigned flags;
};

namespace sio::gpualloc {

enum class Backend { Cpu, Cuda, Hip };

// Idempotent; reads SLOTIO_BACKEND (cpu|cuda|hip) when `backend` is nullptr. pool/sweep constructors call
// it before their first cu* use.
void init(Backend backend = Backend::Cpu, const char* hip_lib = nullptr);
Backend backend();

}  // namespace sio::gpualloc

CUresult cuInit(unsigned flags);
CUresult cuDeviceGet(CUdevice* dev, int ordinal);
CUresult cuDevicePrimaryCtxRetain(CUcontext* ctx, CUdevice dev);
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuMemHostAlloc(void** ptr, size_t bytes, unsigned flags);
CUresult cuMemFreeHost(void* ptr);
CUresult cuMemHostGetDevicePointer(CUdeviceptr* dev, void* host, unsigned flags);
CUresult cuMemGetAllocationGranularity(size_t* gran, const CUmemAllocationProp* prop, unsigned option);
CUresult cuMemAddressReserve(CUdeviceptr* va, size_t bytes, size_t align, CUdeviceptr base, unsigned flags);
CUresult cuMemAddressFree(CUdeviceptr va, size_t bytes);
CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t bytes, const CUmemAllocationProp* prop,
                     unsigned flags);
CUresult cuMemMap(CUdeviceptr va, size_t bytes, size_t offset, CUmemGenericAllocationHandle handle,
                  unsigned flags);
CUresult cuMemSetAccess(CUdeviceptr va, size_t bytes, const CUmemAccessDesc* descs, size_t count);
CUresult cuMemUnmap(CUdeviceptr va, size_t bytes);
CUresult cuMemRelease(CUmemGenericAllocationHandle handle);
CUresult cuGetErrorString(CUresult r, const char** msg);
CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr addr, std::uint32_t value, unsigned flags);
CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr addr, std::uint32_t value, unsigned flags);
