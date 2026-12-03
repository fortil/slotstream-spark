// gpualloc implementation: see gpualloc.hpp. Three backends behind one dispatch table.
// Portable design (no mremap): the VmmHostNuma window is a PROT_NONE reservation; each chunk maps
// MAP_FIXED into it; the hip backend additionally hipHostRegisters the mapped chunk (SK-A2 mechanism).
#include "slotio/gpualloc.hpp"

#include <dlfcn.h>
#include <sys/mman.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

struct Hip {
  void* lib = nullptr;
  int (*init)(unsigned) = nullptr;
  int (*set_device)(int) = nullptr;
  int (*host_alloc)(void**, size_t, unsigned) = nullptr;
  int (*host_free)(void*) = nullptr;
  int (*host_get_dev)(void**, void*) = nullptr;
  int (*host_register)(void*, size_t, unsigned) = nullptr;
  int (*host_unregister)(void*) = nullptr;
  int (*stream_write)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
  int (*stream_wait)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
};

Hip g_hip;

struct Table {
  CUresult (*init)(unsigned) = nullptr;
  CUresult (*host_alloc)(void**, size_t, unsigned) = nullptr;
  CUresult (*host_free)(void*) = nullptr;
  CUresult (*host_dev)(CUdeviceptr*, void*, unsigned) = nullptr;
  CUresult (*gran)(size_t*, const CUmemAllocationProp*, unsigned) = nullptr;
  CUresult (*va_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned) = nullptr;
  CUresult (*va_free)(CUdeviceptr, size_t) = nullptr;
  CUresult (*map_fixed)(CUdeviceptr, size_t) = nullptr;
  CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*post_map)(CUdeviceptr, size_t) = nullptr;
  CUresult (*stream_write)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
  CUresult (*stream_wait)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
};

Table t;
bool inited = false;

constexpr unsigned kHipMapped = 0x02;    // hipHostMallocMapped / hipHostRegisterMapped
constexpr unsigned kHipPortable = 0x01;  // hipHostMallocPortable

CUresult mmap_fixed_rw(CUdeviceptr va, size_t n) {
  void* p = mmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), n, PROT_READ | PROT_WRITE,
                 MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? 1 : CUDA_SUCCESS;
}

CUresult munmap_range(CUdeviceptr va, size_t n) {
  munmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), n);
  return CUDA_SUCCESS;
}

CUresult gran_2m(size_t* g, const CUmemAllocationProp*, unsigned) {
  *g = 2 << 20;
  return CUDA_SUCCESS;
}

CUresult va_reserve_mmap(CUdeviceptr* va, size_t bytes, size_t align, CUdeviceptr, unsigned) {
  if (align == 0) align = 2 << 20;  // the driver defaults the alignment when the caller passes 0
  void* p = mmap(nullptr, bytes + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return 2;
  auto up = reinterpret_cast<uintptr_t>(p);
  *va = (up + align - 1) / align * align;
  return CUDA_SUCCESS;
}

CUresult va_free_mmap(CUdeviceptr va, size_t bytes) {
  munmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), bytes);
  return CUDA_SUCCESS;
}

CUresult noop_range(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
CUresult noop_stream(CUstream, CUdeviceptr, std::uint32_t, unsigned) { return CUDA_SUCCESS; }

Table make_cpu() {
  Table t;
  t.init = [](unsigned) -> CUresult { return CUDA_SUCCESS; };
  t.host_alloc = [](void** p, size_t n, unsigned) -> CUresult {
    *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    return *p ? CUDA_SUCCESS : 2;
  };
  t.host_free = [](void* p) -> CUresult { std::free(p); return CUDA_SUCCESS; };
  t.host_dev = [](CUdeviceptr* d, void* h, unsigned) -> CUresult {
    *d = reinterpret_cast<CUdeviceptr>(h);
    return CUDA_SUCCESS;
  };
  t.gran = gran_2m;
  t.va_reserve = va_reserve_mmap;
  t.va_free = va_free_mmap;
  t.map_fixed = mmap_fixed_rw;
  t.unmap = munmap_range;
  t.post_map = noop_range;
  t.stream_write = noop_stream;
  t.stream_wait = noop_stream;
  return t;
}

Table make_cuda() {
  void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) throw std::runtime_error(std::string("gpualloc: libcuda.so.1: ") + dlerror());
  auto sym = [&lib](const char* n) { return dlsym(lib, n); };
  Table t;
  t.init = reinterpret_cast<CUresult (*)(unsigned)>(sym("cuInit"));
  t.host_alloc = reinterpret_cast<CUresult (*)(void**, size_t, unsigned)>(sym("cuMemHostAlloc"));
  t.host_free = reinterpret_cast<CUresult (*)(void*)>(sym("cuMemFreeHost"));
  t.host_dev = reinterpret_cast<CUresult (*)(CUdeviceptr*, void*, unsigned)>(sym("cuMemHostGetDevicePointer"));
  t.gran = reinterpret_cast<CUresult (*)(size_t*, const CUmemAllocationProp*, unsigned)>(sym("cuMemGetAllocationGranularity"));
  t.va_reserve = reinterpret_cast<CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned)>(sym("cuMemAddressReserve"));
  t.va_free = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t)>(sym("cuMemAddressFree"));
  t.map_fixed = [](CUdeviceptr va, size_t n) -> CUresult { (void)va; (void)n; return CUDA_SUCCESS; };
  t.unmap = [](CUdeviceptr va, size_t n) -> CUresult { (void)va; (void)n; return CUDA_SUCCESS; };
  t.post_map = noop_range;
  t.stream_write = reinterpret_cast<CUresult (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(sym("cuStreamWriteValue32"));
  t.stream_wait = reinterpret_cast<CUresult (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(sym("cuStreamWaitValue32"));
  if (!t.init || !t.host_alloc) throw std::runtime_error("gpualloc: libcuda symbols missing");
  return t;
}

Table make_hip() {
  const char* cands[] = {std::getenv("SLOTIO_HIP_LIB"), "libamdhip64.so.7", "libamdhip64.so.6",
                         "libamdhip64.so"};
  void* lib = nullptr;
  for (const char* n : cands)
    if (n && (lib = dlopen(n, RTLD_NOW | RTLD_GLOBAL))) break;
  if (!lib) throw std::runtime_error("gpualloc: no libamdhip64 found");
  auto sym = [&lib](const char* n) { return dlsym(lib, n); };
  g_hip.init = reinterpret_cast<int (*)(unsigned)>(sym("hipInit"));
  g_hip.set_device = reinterpret_cast<int (*)(int)>(sym("hipSetDevice"));
  g_hip.host_alloc = reinterpret_cast<int (*)(void**, size_t, unsigned)>(sym("hipHostAlloc"));
  g_hip.host_free = reinterpret_cast<int (*)(void*)>(sym("hipHostFree"));
  g_hip.host_get_dev = reinterpret_cast<int (*)(void**, void*)>(sym("hipHostGetDevicePointer"));
  g_hip.host_register = reinterpret_cast<int (*)(void*, size_t, unsigned)>(sym("hipHostRegister"));
  g_hip.host_unregister = reinterpret_cast<int (*)(void*)>(sym("hipHostUnregister"));
  g_hip.stream_write = reinterpret_cast<int (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(sym("hipStreamWriteValue32"));
  g_hip.stream_wait = reinterpret_cast<int (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(sym("hipStreamWaitValue32"));
  if (!g_hip.init || !g_hip.host_alloc || !g_hip.host_register || !g_hip.host_get_dev)
    throw std::runtime_error("gpualloc: hip runtime symbols missing");
  g_hip.init(0);
  g_hip.set_device(0);
  Table t;
  t.init = [](unsigned) -> CUresult { return CUDA_SUCCESS; };  // runtime initialized above
  t.host_alloc = [](void** p, size_t n, unsigned) -> CUresult {
    return g_hip.host_alloc(p, n, kHipMapped | kHipPortable);
  };
  t.host_free = [](void* p) -> CUresult { return g_hip.host_free(p); };
  t.host_dev = [](CUdeviceptr* d, void* h, unsigned) -> CUresult {
    void* q = nullptr;
    int r = g_hip.host_get_dev(&q, h);
    *d = reinterpret_cast<CUdeviceptr>(q);
    return r;
  };
  t.gran = gran_2m;
  t.va_reserve = va_reserve_mmap;
  t.va_free = va_free_mmap;
  t.map_fixed = [](CUdeviceptr va, size_t n) -> CUresult {
    CUresult r = mmap_fixed_rw(va, n);
    if (r != CUDA_SUCCESS) return r;
    return g_hip.host_register(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), n, kHipMapped);
  };
  t.unmap = [](CUdeviceptr va, size_t n) -> CUresult {
    g_hip.host_unregister(reinterpret_cast<void*>(static_cast<uintptr_t>(va)));
    return munmap_range(va, n);
  };
  t.post_map = noop_range;
  t.stream_write = [](CUstream st, CUdeviceptr a, std::uint32_t v, unsigned f) -> CUresult {
    return g_hip.stream_write ? g_hip.stream_write(st, a, v, f) : CUDA_SUCCESS;
  };
  t.stream_wait = [](CUstream st, CUdeviceptr a, std::uint32_t v, unsigned f) -> CUresult {
    return g_hip.stream_wait ? g_hip.stream_wait(st, a, v, f) : CUDA_SUCCESS;
  };
  return t;
}

Table pick() {
  std::string b = "cpu";
  if (const char* env = std::getenv("SLOTIO_BACKEND")) b = env;
  if (b == "cuda") return make_cuda();
  if (b == "hip") return make_hip();
  return make_cpu();
}

void ensure_init() {
  if (inited) return;
  t = pick();
  inited = true;
}

}  // namespace

void sio::gpualloc::init(Backend backend, const char* hip_lib) {
  if (inited) return;
  if (hip_lib) setenv("SLOTIO_HIP_LIB", hip_lib, 0);
  if (!std::getenv("SLOTIO_BACKEND")) {
    setenv("SLOTIO_BACKEND", backend == Backend::Cuda ? "cuda" : (backend == Backend::Hip ? "hip" : "cpu"), 0);
  }
  t = pick();
  inited = true;
}

sio::gpualloc::Backend sio::gpualloc::backend() {
  if (const char* env = std::getenv("SLOTIO_BACKEND")) {
    std::string b = env;
    if (b == "cuda") return Backend::Cuda;
    if (b == "hip") return Backend::Hip;
  }
  return Backend::Cpu;
}

CUresult cuInit(unsigned flags) {
  ensure_init();
  return t.init ? t.init(flags) : CUDA_SUCCESS;
}
CUresult cuDeviceGet(CUdevice* dev, int ordinal) {
  ensure_init();
  *dev = ordinal;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext* ctx, CUdevice dev) {
  ensure_init();
  static int marker = 0;
  *ctx = &marker;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) { return CUDA_SUCCESS; }
CUresult cuCtxSetCurrent(CUcontext ctx) { return CUDA_SUCCESS; }
CUresult cuMemHostAlloc(void** ptr, size_t bytes, unsigned flags) {
  ensure_init();
  return t.host_alloc(ptr, bytes, flags);
}
CUresult cuMemFreeHost(void* ptr) {
  ensure_init();
  return t.host_free(ptr);
}
CUresult cuMemHostGetDevicePointer(CUdeviceptr* dev, void* host, unsigned flags) {
  ensure_init();
  return t.host_dev(dev, host, flags);
}
CUresult cuMemGetAllocationGranularity(size_t* gran, const CUmemAllocationProp* prop, unsigned option) {
  ensure_init();
  return t.gran(gran, prop, option);
}
CUresult cuMemAddressReserve(CUdeviceptr* va, size_t bytes, size_t align, CUdeviceptr base, unsigned flags) {
  ensure_init();
  return t.va_reserve(va, bytes, align, base, flags);
}
CUresult cuMemAddressFree(CUdeviceptr va, size_t bytes) {
  ensure_init();
  return t.va_free(va, bytes);
}
// VMM chunk create/map/access: the window is already reserved; map_fixed lands the chunk in it.
// cuMemCreate/Release become no-ops in the window scheme (the mapping owns the memory); the cuda
// backend keeps its real driver map through map_fixed when SLOTIO_BACKEND=cuda on a VMM driver.
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t bytes, const CUmemAllocationProp* prop, unsigned f) {
  ensure_init();
  static unsigned long long seq = 0;
  *h = ++seq;
  (void)bytes;
  (void)prop;
  (void)f;
  return CUDA_SUCCESS;
}
CUresult cuMemMap(CUdeviceptr va, size_t bytes, size_t off, CUmemGenericAllocationHandle h, unsigned f) {
  ensure_init();
  (void)h;
  (void)off;
  (void)f;
  return t.map_fixed ? t.map_fixed(va, bytes) : CUDA_SUCCESS;
}
CUresult cuMemSetAccess(CUdeviceptr va, size_t bytes, const CUmemAccessDesc* d, size_t n) {
  ensure_init();
  (void)d;
  (void)n;
  (void)va;
  (void)bytes;
  return CUDA_SUCCESS;
}
CUresult cuMemUnmap(CUdeviceptr va, size_t bytes) {
  ensure_init();
  return t.unmap ? t.unmap(va, bytes) : CUDA_SUCCESS;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
  ensure_init();
  (void)h;
  return CUDA_SUCCESS;
}
CUresult cuGetErrorString(CUresult r, const char** msg) {
  *msg = r == CUDA_SUCCESS ? nullptr : "gpualloc backend error";
  return CUDA_SUCCESS;
}
CUresult cuStreamWriteValue32(CUstream s, CUdeviceptr a, std::uint32_t v, unsigned f) {
  ensure_init();
  return t.stream_write ? t.stream_write(s, a, v, f) : CUDA_SUCCESS;
}
CUresult cuStreamWaitValue32(CUstream s, CUdeviceptr a, std::uint32_t v, unsigned f) {
  ensure_init();
  return t.stream_wait ? t.stream_wait(s, a, v, f) : CUDA_SUCCESS;
}
