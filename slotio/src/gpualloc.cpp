// gpualloc implementation: see gpualloc.hpp. Two dispatch modes behind one set of cu* names:
//   Real (cuda): every call forwards to the resolved libcuda.so.1 symbol, so the Spark keeps the
//                real VMM host-NUMA path bit-for-bit.
//   Window (cpu, hip): the reserved window is a PROT_NONE mmap; each chunk lands RW with MAP_FIXED
//                and un-mapping re-guards it PROT_NONE (the window stays intact until destruction);
//                the hip backend additionally hipHostRegisters the chunk and asserts that the
//                device pointer equals the host VA (UMA invariant).
#include "slotio/gpualloc.hpp"

#include <dlfcn.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

#ifndef SLOTIO_DEFAULT_BACKEND
#define SLOTIO_DEFAULT_BACKEND "cpu"
#endif

namespace {

// --- cuda.h layout pins (the struct crosses the dlopen boundary when the cuda backend forwards it)
static_assert(sizeof(CUmemAllocationProp) == 32, "CUmemAllocationProp must match cuda.h on LP64");
static_assert(offsetof(CUmemAllocationProp, location) == 8, "location offset must match cuda.h");
static_assert(offsetof(CUmemAllocationProp, win32HandleMetaData) == 16, "win32 offset must match cuda.h");
static_assert(offsetof(CUmemAllocationProp, allocFlags) == 24, "allocFlags offset must match cuda.h");

// --- real driver ops (cuda backend) -----------------------------------------------------------
struct RealOps {
  CUresult (*init)(unsigned) = nullptr;
  CUresult (*device_get)(CUdevice*, int) = nullptr;
  CUresult (*ctx_retain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*ctx_release)(CUdevice) = nullptr;
  CUresult (*ctx_set_current)(CUcontext) = nullptr;
  CUresult (*host_alloc)(void**, size_t, unsigned) = nullptr;
  CUresult (*host_free)(void*) = nullptr;
  CUresult (*host_dev)(CUdeviceptr*, void*, unsigned) = nullptr;
  CUresult (*gran)(size_t*, const CUmemAllocationProp*, unsigned) = nullptr;
  CUresult (*va_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned) = nullptr;
  CUresult (*va_free)(CUdeviceptr, size_t) = nullptr;
  CUresult (*mem_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned) = nullptr;
  CUresult (*mem_map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned) = nullptr;
  CUresult (*mem_set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
  CUresult (*mem_unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*error_string)(CUresult, const char**) = nullptr;
  CUresult (*stream_write)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
  CUresult (*stream_wait)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
};

// --- HIP runtime ops (hip backend) ------------------------------------------------------------
struct HipOps {
  int (*init)(unsigned) = nullptr;
  int (*set_device)(int) = nullptr;
  int (*host_alloc)(void**, size_t, unsigned) = nullptr;
  int (*host_free)(void*) = nullptr;
  int (*host_get_dev)(void**, void*, unsigned) = nullptr;   // hipHostGetDevicePointer takes flags
  int (*host_register)(void*, size_t, unsigned) = nullptr;
  int (*host_unregister)(void*) = nullptr;
  int (*stream_write)(void*, void*, std::uint32_t, unsigned) = nullptr;  // addr is void* in HIP
  int (*stream_wait)(void*, void*, std::uint32_t, unsigned) = nullptr;
  const char* (*error_string)(int) = nullptr;
};

// --- window ops (cpu/hip backends) ------------------------------------------------------------
struct WindowOps {
  CUresult (*host_alloc)(void**, size_t, unsigned) = nullptr;
  CUresult (*host_free)(void*) = nullptr;
  CUresult (*host_dev)(CUdeviceptr*, void*, unsigned) = nullptr;
  CUresult (*va_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned) = nullptr;
  CUresult (*va_free)(CUdeviceptr, size_t) = nullptr;
  CUresult (*map_chunk)(CUdeviceptr, size_t) = nullptr;
  CUresult (*unmap_chunk)(CUdeviceptr, size_t) = nullptr;
  CUresult (*stream_write)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
  CUresult (*stream_wait)(CUstream, CUdeviceptr, std::uint32_t, unsigned) = nullptr;
};

RealOps g_real;
HipOps g_hip;
WindowOps g_win;
sio::gpualloc::Backend g_backend = sio::gpualloc::Backend::Cpu;
bool g_real_mode = false;
bool g_ready = false;
std::once_flag g_once;

constexpr unsigned kHipMapped = 0x02;    // hipHostMallocMapped / hipHostRegisterMapped
constexpr unsigned kHipPortable = 0x01;  // hipHostMallocPortable

CUresult guard_protect_none(CUdeviceptr va, size_t n) {
  void* p = mmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), n, PROT_NONE,
                 MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  return p == MAP_FAILED ? 1 : CUDA_SUCCESS;
}

CUresult map_fixed_rw(CUdeviceptr va, size_t n) {
  void* p = mmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), n, PROT_READ | PROT_WRITE,
                 MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? 1 : CUDA_SUCCESS;
}

CUresult va_reserve_mmap(CUdeviceptr* va, size_t bytes, size_t align, CUdeviceptr, unsigned) {
  constexpr size_t kPage = 4096;
  if (align == 0) align = 2 << 20;  // the driver defaults the alignment when the caller passes 0
  if ((align & (align - 1)) != 0 || align < kPage) return 2;
  size_t round = (bytes % kPage) ? kPage - (bytes % kPage) : 0;
  void* p = mmap(nullptr, bytes + round + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return 2;
  auto up = reinterpret_cast<uintptr_t>(p);
  uintptr_t aligned = (up + align - 1) / align * align;
  size_t prefix = aligned - up;
  size_t suffix = (up + bytes + round + align) - (aligned + bytes);
  if (prefix && munmap(reinterpret_cast<void*>(up), prefix) != 0) return 2;
  if (suffix && munmap(reinterpret_cast<void*>(aligned + bytes + round), suffix) != 0) return 2;
  *va = aligned;
  return CUDA_SUCCESS;
}

CUresult va_free_mmap(CUdeviceptr va, size_t bytes) {
  munmap(reinterpret_cast<void*>(static_cast<uintptr_t>(va)), bytes);
  return CUDA_SUCCESS;
}

CUresult gran_2m(size_t* g, const CUmemAllocationProp*, unsigned) {
  *g = 2 << 20;
  return CUDA_SUCCESS;
}

// --- backend setup -----------------------------------------------------------------------------
std::string dl_error() {
  const char* e = dlerror();
  return e ? e : "unknown dlopen/dlsym failure";
}

void setup_cpu() {
  g_win.host_alloc = [](void** p, size_t n, unsigned) -> CUresult {
    if (n == 0) n = 4096;  // aligned_alloc(4096, 0) is implementation-defined
    *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    return *p ? CUDA_SUCCESS : 2;
  };
  g_win.host_free = [](void* p) -> CUresult { std::free(p); return CUDA_SUCCESS; };
  g_win.host_dev = [](CUdeviceptr* d, void* h, unsigned) -> CUresult {
    *d = reinterpret_cast<CUdeviceptr>(h);
    return CUDA_SUCCESS;
  };
  g_win.va_reserve = va_reserve_mmap;
  g_win.va_free = va_free_mmap;
  g_win.map_chunk = map_fixed_rw;
  g_win.unmap_chunk = guard_protect_none;
  // the cpu device pointer is the host VA, so stream ops are a store and a spin
  g_win.stream_write = [](CUstream, CUdeviceptr a, std::uint32_t v, unsigned) -> CUresult {
    *reinterpret_cast<volatile std::uint32_t*>(static_cast<uintptr_t>(a)) = v;
    return CUDA_SUCCESS;
  };
  g_win.stream_wait = [](CUstream, CUdeviceptr a, std::uint32_t v, unsigned) -> CUresult {
    auto* p = reinterpret_cast<volatile std::uint32_t*>(static_cast<uintptr_t>(a));
    while (*p != v) sched_yield();
    return CUDA_SUCCESS;
  };
  g_backend = sio::gpualloc::Backend::Cpu;
  g_real_mode = false;
}

void setup_real() {
  void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!lib) throw std::runtime_error("gpualloc: libcuda.so.1: " + dl_error());
  auto sym = [&lib](const char* n) { return dlsym(lib, n); };
  auto req = [&sym](const char* n) {
    void* p = sym(n);
    if (!p) throw std::runtime_error("gpualloc: libcuda symbol missing: " + std::string(n));
    return p;
  };
  // the 64-bit pointer variants are the _v2 symbols on CUDA 12/13; fall back to the plain name
  auto sym2 = [&sym, &req](const char* v2, const char* plain) {
    void* p = sym(v2);
    return p ? p : req(plain);
  };
  g_real.init = reinterpret_cast<CUresult (*)(unsigned)>(req("cuInit"));
  g_real.device_get = reinterpret_cast<CUresult (*)(CUdevice*, int)>(req("cuDeviceGet"));
  g_real.ctx_retain = reinterpret_cast<CUresult (*)(CUcontext*, CUdevice)>(req("cuDevicePrimaryCtxRetain"));
  g_real.ctx_release = reinterpret_cast<CUresult (*)(CUdevice)>(req("cuDevicePrimaryCtxRelease"));
  g_real.ctx_set_current = reinterpret_cast<CUresult (*)(CUcontext)>(req("cuCtxSetCurrent"));
  g_real.host_alloc = reinterpret_cast<CUresult (*)(void**, size_t, unsigned)>(req("cuMemHostAlloc"));
  g_real.host_free = reinterpret_cast<CUresult (*)(void*)>(req("cuMemFreeHost"));
  g_real.host_dev = reinterpret_cast<CUresult (*)(CUdeviceptr*, void*, unsigned)>(
      sym2("cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"));
  g_real.gran = reinterpret_cast<CUresult (*)(size_t*, const CUmemAllocationProp*, unsigned)>(
      req("cuMemGetAllocationGranularity"));
  g_real.va_reserve = reinterpret_cast<CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned)>(
      req("cuMemAddressReserve"));
  g_real.va_free = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t)>(req("cuMemAddressFree"));
  g_real.mem_create = reinterpret_cast<CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                                    const CUmemAllocationProp*, unsigned)>(req("cuMemCreate"));
  g_real.mem_map = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                                                 unsigned)>(req("cuMemMap"));
  g_real.mem_set_access = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t)>(
      req("cuMemSetAccess"));
  g_real.mem_unmap = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t)>(req("cuMemUnmap"));
  g_real.mem_release = reinterpret_cast<CUresult (*)(CUmemGenericAllocationHandle)>(req("cuMemRelease"));
  g_real.error_string = reinterpret_cast<CUresult (*)(CUresult, const char**)>(req("cuGetErrorString"));
  g_real.stream_write = reinterpret_cast<CUresult (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(
      sym2("cuStreamWriteValue32_v2", "cuStreamWriteValue32"));
  g_real.stream_wait = reinterpret_cast<CUresult (*)(CUstream, CUdeviceptr, std::uint32_t, unsigned)>(
      sym2("cuStreamWaitValue32_v2", "cuStreamWaitValue32"));
  g_backend = sio::gpualloc::Backend::Cuda;
  g_real_mode = true;
}

void setup_hip(const char* hip_lib) {
  const char* cands[] = {hip_lib, std::getenv("SLOTIO_HIP_LIB"), "libamdhip64.so.7", "libamdhip64.so.6",
                         "libamdhip64.so"};
  void* lib = nullptr;
  const char* used = nullptr;
  for (const char* n : cands) {
    if (!n) continue;
    lib = dlopen(n, RTLD_NOW | RTLD_LOCAL);
    if (lib) {
      used = n;
      break;
    }
    if (n == hip_lib || (hip_lib == nullptr && n == std::getenv("SLOTIO_HIP_LIB")))
      throw std::runtime_error("gpualloc: SLOTIO_HIP_LIB '" + std::string(n) + "': " + dl_error());
  }
  if (!lib) throw std::runtime_error("gpualloc: no libamdhip64 found");
  (void)used;
  auto req = [&lib](const char* n) {
    void* p = dlsym(lib, n);
    if (!p) throw std::runtime_error("gpualloc: hip symbol missing: " + std::string(n));
    return p;
  };
  g_hip.init = reinterpret_cast<int (*)(unsigned)>(req("hipInit"));
  g_hip.set_device = reinterpret_cast<int (*)(int)>(req("hipSetDevice"));
  g_hip.host_alloc = reinterpret_cast<int (*)(void**, size_t, unsigned)>(req("hipHostAlloc"));
  g_hip.host_free = reinterpret_cast<int (*)(void*)>(req("hipHostFree"));
  g_hip.host_get_dev = reinterpret_cast<int (*)(void**, void*, unsigned)>(req("hipHostGetDevicePointer"));
  g_hip.host_register = reinterpret_cast<int (*)(void*, size_t, unsigned)>(req("hipHostRegister"));
  g_hip.host_unregister = reinterpret_cast<int (*)(void*)>(req("hipHostUnregister"));
  g_hip.stream_write = reinterpret_cast<int (*)(void*, void*, std::uint32_t, unsigned)>(req("hipStreamWriteValue32"));
  g_hip.stream_wait = reinterpret_cast<int (*)(void*, void*, std::uint32_t, unsigned)>(req("hipStreamWaitValue32"));
  g_hip.error_string = reinterpret_cast<const char* (*)(int)>(req("hipGetErrorString"));
  if (g_hip.init(0) != 0) throw std::runtime_error("gpualloc: hipInit failed");
  if (g_hip.set_device(0) != 0) throw std::runtime_error("gpualloc: hipSetDevice(0) failed");

  g_win.host_alloc = [](void** p, size_t n, unsigned) -> CUresult {
    return g_hip.host_alloc(p, n, kHipMapped | kHipPortable);
  };
  g_win.host_free = [](void* p) -> CUresult { return g_hip.host_free(p); };
  g_win.host_dev = [](CUdeviceptr* d, void* h, unsigned) -> CUresult {
    void* q = nullptr;
    int r = g_hip.host_get_dev(&q, h, 0);
    if (r != 0) return r;
    *d = reinterpret_cast<CUdeviceptr>(q);
    return CUDA_SUCCESS;
  };
  g_win.va_reserve = va_reserve_mmap;
  g_win.va_free = va_free_mmap;
  g_win.map_chunk = [](CUdeviceptr va, size_t n) -> CUresult {
    if (CUresult r = map_fixed_rw(va, n); r != CUDA_SUCCESS) return r;
    void* host = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    if (int r = g_hip.host_register(host, n, kHipMapped); r != 0) {
      guard_protect_none(va, n);  // restore the window guard; the chunk never became usable
      return r;
    }
    void* dev = nullptr;
    if (int r = g_hip.host_get_dev(&dev, host, 0); r != 0 || dev != host) {
      if (r == 0) r = 2;  // UMA invariant: the device pointer must be the host VA
      (void)g_hip.host_unregister(host);
      guard_protect_none(va, n);
      return r;
    }
    return CUDA_SUCCESS;
  };
  g_win.unmap_chunk = [](CUdeviceptr va, size_t n) -> CUresult {
    if (int r = g_hip.host_unregister(reinterpret_cast<void*>(static_cast<uintptr_t>(va))); r != 0) return r;
    return guard_protect_none(va, n);
  };
  g_win.stream_write = [](CUstream st, CUdeviceptr a, std::uint32_t v, unsigned f) -> CUresult {
    return g_hip.stream_write(st, reinterpret_cast<void*>(static_cast<uintptr_t>(a)), v, f);
  };
  g_win.stream_wait = [](CUstream st, CUdeviceptr a, std::uint32_t v, unsigned f) -> CUresult {
    return g_hip.stream_wait(st, reinterpret_cast<void*>(static_cast<uintptr_t>(a)), v, f);
  };
  g_backend = sio::gpualloc::Backend::Hip;
  g_real_mode = false;
}

void setup_from_env(sio::gpualloc::Backend requested, const char* hip_lib) {
  std::string be;
  const char* env = std::getenv("SLOTIO_BACKEND");
  if (env) be = env;
  else if (requested != sio::gpualloc::Backend::Cpu)
    be = requested == sio::gpualloc::Backend::Cuda ? "cuda" : "hip";
  else be = SLOTIO_DEFAULT_BACKEND;
  if (be == "cuda") setup_real();
  else if (be == "hip") setup_hip(hip_lib);
  else if (be == "cpu") setup_cpu();
  else throw std::runtime_error("gpualloc: unknown SLOTIO_BACKEND '" + be + "' (cpu|cuda|hip)");
  g_ready = true;
}

const WindowOps& win() { return g_win; }
const RealOps& real() { return g_real; }

}  // namespace

void sio::gpualloc::init(Backend backend, const char* hip_lib) {
  // the arguments are captured by the once-lambda of the winning call: no shared state is
  // written before call_once, and an explicit SLOTIO_BACKEND env still overrides the request
  std::call_once(g_once, [backend, hip_lib] { setup_from_env(backend, hip_lib); });
}

sio::gpualloc::Backend sio::gpualloc::backend() {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_backend;
}

CUresult cuInit(unsigned flags) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().init(flags) : CUDA_SUCCESS;  // hip/cpu initialized at setup
}
CUresult cuDeviceGet(CUdevice* dev, int ordinal) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().device_get(dev, ordinal);
  *dev = ordinal;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext* ctx, CUdevice dev) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().ctx_retain(ctx, dev);
  static int marker = 0;
  *ctx = &marker;
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().ctx_release(dev) : CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext ctx) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().ctx_set_current(ctx) : CUDA_SUCCESS;
}
CUresult cuMemHostAlloc(void** ptr, size_t bytes, unsigned flags) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().host_alloc(ptr, bytes, flags) : win().host_alloc(ptr, bytes, flags);
}
CUresult cuMemFreeHost(void* ptr) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().host_free(ptr) : win().host_free(ptr);
}
CUresult cuMemHostGetDevicePointer(CUdeviceptr* dev, void* host, unsigned flags) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().host_dev(dev, host, flags) : win().host_dev(dev, host, flags);
}
CUresult cuMemGetAllocationGranularity(size_t* gran, const CUmemAllocationProp* prop, unsigned option) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().gran(gran, prop, option) : gran_2m(gran, prop, option);
}
CUresult cuMemAddressReserve(CUdeviceptr* va, size_t bytes, size_t align, CUdeviceptr base, unsigned flags) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().va_reserve(va, bytes, align, base, flags)
                     : win().va_reserve(va, bytes, align, base, flags);
}
CUresult cuMemAddressFree(CUdeviceptr va, size_t bytes) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().va_free(va, bytes) : win().va_free(va, bytes);
}
// VMM chunk create/map/access: window mode lands the chunk in the reserved window; real mode
// forwards every step to the driver so host-NUMA memory behaves exactly as on the Spark.
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t bytes, const CUmemAllocationProp* prop, unsigned f) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().mem_create(h, bytes, prop, f);
  static unsigned long long seq = 0;
  *h = ++seq;
  (void)bytes;
  (void)prop;
  (void)f;
  return CUDA_SUCCESS;
}
CUresult cuMemMap(CUdeviceptr va, size_t bytes, size_t off, CUmemGenericAllocationHandle h, unsigned f) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().mem_map(va, bytes, off, h, f);
  (void)h;
  (void)off;
  (void)f;
  return win().map_chunk(va, bytes);
}
CUresult cuMemSetAccess(CUdeviceptr va, size_t bytes, const CUmemAccessDesc* d, size_t n) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().mem_set_access(va, bytes, d, n);
  (void)d;
  (void)n;
  (void)va;
  (void)bytes;
  return CUDA_SUCCESS;
}
CUresult cuMemUnmap(CUdeviceptr va, size_t bytes) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().mem_unmap(va, bytes);
  return win().unmap_chunk(va, bytes);
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().mem_release(h) : CUDA_SUCCESS;
}
CUresult cuGetErrorString(CUresult r, const char** msg) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  if (g_real_mode) return real().error_string(r, msg);
  if (g_backend == sio::gpualloc::Backend::Hip) {
    *msg = g_hip.error_string(r);
    return CUDA_SUCCESS;
  }
  *msg = r == CUDA_SUCCESS ? nullptr : "gpualloc cpu backend error";
  return CUDA_SUCCESS;
}
CUresult cuStreamWriteValue32(CUstream s, CUdeviceptr a, std::uint32_t v, unsigned f) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().stream_write(s, a, v, f) : win().stream_write(s, a, v, f);
}
CUresult cuStreamWaitValue32(CUstream s, CUdeviceptr a, std::uint32_t v, unsigned f) {
  std::call_once(g_once, [] { setup_from_env(sio::gpualloc::Backend::Cpu, nullptr); });
  return g_real_mode ? real().stream_wait(s, a, v, f) : win().stream_wait(s, a, v, f);
}
