// Driver-API shim: the cu* names slotio uses, resolved per backend at runtime. No CUDA toolkit at build time.
// Backends (SLOTIO_BACKEND env, default from SLOTIO_DEFAULT_BACKEND at build time, itself "cpu"; SLOTIO_HIP_LIB
// overrides the HIP library name):
//   cuda: dlopen libcuda.so.1 -> every call forwards to the real driver, so the Spark keeps its
//         VMM host-NUMA behavior bit-for-bit (cuMemCreate/Map/SetAccess are real driver calls).
//   hip:  dlopen libamdhip64.so.{7,6,} -> HIP runtime; the VMM-NUMA memory kind becomes a reserved
//         window with MAP_FIXED chunks + hipHostRegister(Mapped) (the SK-A2-proven mechanism).
//   cpu:  plain host memory, device pointer = host VA; runs the ctest suite on any machine.
// Semantics: HostAlloc = pinned/mapped/portable; the window is reserved PROT_NONE and each chunk
// lands RW inside it; unmapping a chunk re-guards it PROT_NONE (the window stays intact until the
// whole pool is destroyed). Stream ops write/wait a word at the (host) address: cuda/hip forward,
// cpu stores and spins.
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
constexpr unsigned CU_MEM_ALLOC_TYPE_PINNED = 1;  // cuda.h CUmemAllocationType
constexpr unsigned CU_MEM_LOCATION_TYPE_INVALID = 0;
constexpr unsigned CU_MEM_LOCATION_TYPE_DEVICE = 1;           // cuda.h: DEVICE, not 0
constexpr unsigned CU_MEM_LOCATION_TYPE_HOST = 2;
constexpr unsigned CU_MEM_LOCATION_TYPE_HOST_NUMA = 3;        // cuda.h: HOST_NUMA is 3
constexpr unsigned CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT = 4;
constexpr unsigned CU_MEM_ALLOCATION_TYPE_PINNED = CU_MEM_ALLOC_TYPE_PINNED;
constexpr unsigned CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0;
constexpr unsigned CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3;

struct CUmemLocation {
  unsigned type;
  int id;
};

// Field order must match cuda.h exactly when the cuda backend forwards the struct to the real
// driver; static_asserts in gpualloc.cpp pin the layout the CUDA 12/13 headers define.
struct CUmemAllocationProp {
  unsigned type;
  unsigned requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;
    unsigned char reserved[4];
  } allocFlags;
};

struct CUmemAccessDesc {
  CUmemLocation location;
  unsigned flags;
};

namespace sio::gpualloc {

enum class Backend { Cpu, Cuda, Hip };

// Idempotent; reads SLOTIO_BACKEND ("cpu" | "cuda" | "hip"; anything else throws) when `backend`
// is Backend::Cpu and the env var is unset. pool/sweep constructors call it before their first
// cu* use.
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
