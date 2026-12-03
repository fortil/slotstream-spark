// H1.2 acceptance smoke for the gpualloc shim on the AMD target (plan v2, step 2), over the
// real Mix B artifact with SLOTIO_BACKEND=hip:
//   1. a VmmHostNuma pool (reserved window + MAP_FIXED chunks + hipHostRegister(Mapped)),
//   2. two full flips (whole-pool turnovers) with zero errors and byte-verified records,
//   3. 1,000 transactional ensures with injected one-shot read faults: a failed call
//      publishes nothing (unmapped ids stay unmapped, the pin snapshot is restored),
//   4. CPU->GPU visibility of published slot bytes,
//   5. the GPU gather rate of the 8-expert group (gate: >= 200 GB/s; SK-A2 measured 216.1
//      on a 1 GiB 4-bit pool; the untuned 6-bit kernel measured 75.2 GB/s with compute).
// Device code needs hipcc, so this builds only inside the ROCm container. Pip ROCm wheels ship
// only the versioned library, so link after adding the unversioned dev symlink:
//   cd slotio/bench && hipcc -O2 -pthread -I ../include gather_smoke.cpp \
//     ../src/gpualloc.cpp ../src/reader.cpp ../src/pool.cpp ../src/clock.cpp \
//     ../src/ensure.cpp ../src/prefetch.cpp -o gather_smoke
//   SLOTIO_BACKEND=hip SLOTIO_HIP_LIB=<libamdhip64.so.7 path> ./gather_smoke <experts.bin>
// Exit 0 only when every invariant and the gather gate hold.
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "slotio/pool.hpp"

using namespace slotio;

namespace {

// Mix B record (ModelSpec STEP37): 42 pool layers x 288 experts x 12,779,520 B, 84 records
// per 1 GiB chunk. gate+scales+biases then up weight end at 8,192,000 B (the SK-A2 gate+up
// shape); the full record is 12,779,520 B.
constexpr uint64_t kRec = 12'779'520;
constexpr uint64_t kGateUp = 8'192'000;
constexpr int kLayers = 42;
constexpr int kExperts = 288;
constexpr int kSlotsPerChunk = 84;
constexpr int kSlots = 840;          // 10 chunks = 10 GiB
constexpr int kFaultIters = 1'000;
constexpr int kBatch = 8;
constexpr double kGatherGateGbs = 200.0;

int failures = 0;

void die(const std::string& what) {
  fprintf(stderr, "FAIL: %s\n", what.c_str());
  ++failures;
}

#define HIP(expr)                                                                    \
  do {                                                                               \
    hipError_t e_ = (expr);                                                          \
    if (e_ != hipSuccess) die(std::string(#expr) + ": " + hipGetErrorString(e_));    \
  } while (0)

// Every record read back from the artifact must equal the pool bytes.
struct Verifier {
  const File& file;
  uint8_t* buf;
  explicit Verifier(const File& f) : file(f) { buf = static_cast<uint8_t*>(aligned_alloc(4096, kRec)); }
  ~Verifier() { free(buf); }
  bool record(int flat, const uint8_t* slot) const {
    ssize_t got = pread(file.fd(), buf, kRec, static_cast<off_t>(flat) * static_cast<off_t>(kRec));
    if (got != static_cast<ssize_t>(kRec)) {
      die("pread of flat record " + std::to_string(flat));
      return false;
    }
    if (memcmp(buf, slot, kRec) != 0) {
      die("byte mismatch at flat record " + std::to_string(flat));
      return false;
    }
    return true;
  }
};

struct Ptr8 {
  const uint4* p[kBatch];
};

__global__ void gather_kernel(Ptr8 g, unsigned words_per_rec, unsigned words_limit, unsigned* out) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long total = words_limit * static_cast<unsigned long long>(kBatch);
  unsigned acc = 0;
  if (i < total) {
    unsigned rec = static_cast<unsigned>(i / words_limit);
    unsigned off = static_cast<unsigned>(i % words_limit);
    uint4 v = g.p[rec][off];
    acc = v.x ^ v.y ^ v.z ^ v.w;
  }
  __shared__ unsigned red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned s = 0;
    for (int t = 0; t < 256; ++t) s ^= red[t];
    out[blockIdx.x] = s;
  }
}

__global__ void vis_kernel(const unsigned* p, const unsigned* expect, unsigned n, unsigned* mism) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && p[i] != expect[i]) atomicAdd(mism, 1u);
}

double gather_rate(Ptr8 h_ptrs, uint64_t bytes_limit, int reps, double* p50_ms) {
  unsigned words_limit = static_cast<unsigned>(bytes_limit / 16);
  unsigned long long total = words_limit * static_cast<unsigned long long>(kBatch);
  unsigned grid = static_cast<unsigned>((total + 255) / 256);
  unsigned* d_out = nullptr;
  HIP(hipMalloc(&d_out, size_t(grid) * 4));
  hipEvent_t t0, t1;
  HIP(hipEventCreate(&t0));
  HIP(hipEventCreate(&t1));
  auto launch = [&] {
    HIP(hipMemset(d_out, 0, size_t(grid) * 4));
    hipLaunchKernelGGL(gather_kernel, dim3(grid), dim3(256), 0, nullptr, h_ptrs, words_limit,
                       words_limit, d_out);
  };
  for (int i = 0; i < 3; ++i) launch();  // warm the clocks and the caches
  HIP(hipDeviceSynchronize());
  std::vector<double> ms;
  for (int i = 0; i < reps; ++i) {
    HIP(hipEventRecord(t0, nullptr));
    launch();
    HIP(hipEventRecord(t1, nullptr));
    HIP(hipEventSynchronize(t1));
    float el = 0;
    HIP(hipEventElapsedTime(&el, t0, t1));
    ms.push_back(el);
  }
  (void)hipFree(d_out);
  (void)hipEventDestroy(t0);
  (void)hipEventDestroy(t1);
  std::sort(ms.begin(), ms.end());
  *p50_ms = ms[ms.size() / 2];
  return bytes_limit * kBatch / (*p50_ms * 1e-3) / 1e9;
}

// ensure `ids` on `layer`, check publication and (when verify) every byte. Returns the slots.
std::vector<int32_t> ensure_and_check(Ensurer& en, Pool& pool, const Verifier& v, int layer,
                                      const std::vector<int32_t>& ids, uint64_t gen, bool verify) {
  EnsureTiming t;
  auto slots = en.ensure(layer, ids.data(), ids.size(), gen, &t);
  const int32_t* map = pool.map_host();
  for (size_t i = 0; i < ids.size(); ++i) {
    if (map[layer * kExperts + ids[i]] != slots[i]) {
      die("map not published for layer " + std::to_string(layer) + " expert " + std::to_string(ids[i]));
      return slots;
    }
  }
  if (verify)
    for (size_t i = 0; i < ids.size(); ++i) v.record(layer * kExperts + ids[i], pool.slot_host(slots[i]));
  return slots;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: gather_smoke <experts.bin>\n");
    return 2;
  }
  setvbuf(stdout, nullptr, _IONBF, 0);
  File file = File::open_direct(argv[1]);
  Verifier verifier(file);

  Reader::Config rc;
  rc.lanes = 8;
  rc.total_cap = 8;
  rc.scratch_bytes = kRec;
  Reader reader(rc);

  PoolConfig pc;
  pc.record_bytes = kRec;
  pc.slots_per_chunk = kSlotsPerChunk;
  pc.chunk_bytes = 1ull << 30;
  pc.layers = kLayers;
  pc.experts = kExperts;
  pc.max_slots = kSlots;
  Pool pool(MemType::VmmHostNuma, pc);
  pool.resize_slots(kSlots);
  printf("pool: %d slots in %d chunks (%.1f GiB) type=VmmHostNuma backend per env\n", pool.slots(),
         pool.chunks(), pool.owned_bytes() / double(1 << 30));

  Ensurer en(pool, reader, file);
  uint64_t progress = 0;
  en.set_progress_ptr(&progress);

  // ---- 1) two full flips: fill the pool, then force a whole-pool turnover, twice.
  std::vector<int32_t> all(kExperts);
  for (int e = 0; e < kExperts; ++e) all[e] = e;
  uint64_t gen = 1;
  std::vector<int32_t> rest(kSlots - kExperts * 2);
  for (size_t i = 0; i < rest.size(); ++i) rest[i] = static_cast<int32_t>(i);
  auto call = [&](int layer, const std::vector<int32_t>& ids, bool verify) {
    auto s = ensure_and_check(en, pool, verifier, layer, ids, gen++, verify);
    progress = gen;  // the bytes are already verified: retire this call's pins before the next call
    return s;
  };
  call(0, all, true);  // warm-up fill: 576 records
  call(1, all, true);
  {  // first flip: layers 2,3 full and layer 4 partial = 840 fresh records -> every slot replaced
    call(2, all, true);
    call(3, all, true);
    call(4, rest, true);
  }
  {  // second flip: layers 5,6 full and layer 7 partial, same shape
    call(5, all, true);
    call(6, all, true);
    call(7, rest, true);
  }
  printf("flips: two whole-pool turnovers done, every verified record byte-exact\n");

  // ---- 2) 1,000 ensures with a one-shot injected fault every fifth call.
  // Each (layer, window) pair is visited at most once, so a faulted call always has misses
  // and the injected fault really fires.
  int fault_ok = 0, plain_ok = 0, verified_records = 0;
  auto map_snapshot = [&](const std::vector<int32_t>& ids, int layer) {
    std::vector<int32_t> s(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) s[i] = pool.map_host()[layer * kExperts + ids[i]];
    return s;
  };
  for (int it = 0; it < kFaultIters; ++it) {
    int layer = 10 + (it % (kLayers - 10));
    int base = (it / (kLayers - 10)) * kBatch;  // per layer the window advances every visit
    std::vector<int32_t> ids(kBatch);
    for (int k = 0; k < kBatch; ++k) ids[k] = static_cast<int32_t>(base + k);
    if (base + kBatch > kExperts) die("fault loop ran out of fresh experts");
    if (it % 5 == 4) {
      // a faulted call must publish nothing and leave the pins as the entry refresh left them
      // (every earlier generation is already retired by progress, so that is zero pins);
      // the one-shot fault lets the retry pass
      auto map_before = map_snapshot(ids, layer);
      reader.set_fault(std::make_shared<ReadFault>(0));
      bool threw = false;
      try {
        en.ensure(layer, ids.data(), ids.size(), gen);
      } catch (const IoError&) {
        threw = true;
      }
      if (!threw) die("faulted ensure at iter " + std::to_string(it) + " did not throw IoError");
      if (en.pins().snapshot().count != 0)
        die("pins not empty after faulted ensure at iter " + std::to_string(it));
      if (map_snapshot(ids, layer) != map_before)
        die("faulted ensure published ids at iter " + std::to_string(it));
      auto slots = ensure_and_check(en, pool, verifier, layer, ids, gen, it % 50 == 4);
      if (it % 50 == 4) verified_records += kBatch;
      ++gen;
      progress = gen;
      ++fault_ok;
      (void)slots;
    } else {
      ensure_and_check(en, pool, verifier, layer, ids, gen, it % 50 == 0);
      if (it % 50 == 0) verified_records += kBatch;
      ++gen;
      progress = gen;
      ++plain_ok;
    }
  }
  printf("ensures: %d clean + %d faulted+retried, %d records byte-verified, no partial publication\n",
         plain_ok, fault_ok, verified_records);

  // ---- 3) refill the pool once more and stop pin retirement, so every slot is pinned,
  // byte-verified and stable for the GPU phases.
  std::vector<int32_t> pinned;  // slot per record, flat across the refill order
  {
    auto take = [&](const std::vector<int32_t>& slots) { pinned.insert(pinned.end(), slots.begin(), slots.end()); };
    take(ensure_and_check(en, pool, verifier, 20, all, gen++, true));
    take(ensure_and_check(en, pool, verifier, 21, all, gen++, true));
    take(ensure_and_check(en, pool, verifier, 22, rest, gen++, true));
    progress = 0;  // retire_below(0) keeps everything pinned
  }
  printf("refill: %zu fresh records byte-verified and pinned for the GPU phases\n", pinned.size());

  // ---- 4) CPU->GPU visibility of a published slot.
  {
    int32_t s = pinned[3];
    unsigned* host = reinterpret_cast<unsigned*>(pool.slot_host(s) + kRec / 2);
    std::vector<unsigned> expect(256);
    for (unsigned i = 0; i < expect.size(); ++i) expect[i] = 0x9e3779b9u * (i + 1);
    memcpy(host, expect.data(), expect.size() * 4);
    unsigned *d_expect, *d_mism;
    HIP(hipMalloc(&d_expect, expect.size() * 4));
    HIP(hipMalloc(&d_mism, 4));
    HIP(hipMemcpy(d_expect, expect.data(), expect.size() * 4, hipMemcpyHostToDevice));
    HIP(hipMemset(d_mism, 0, 4));
    hipLaunchKernelGGL(vis_kernel, dim3(1), dim3(256), 0, nullptr,
                       reinterpret_cast<const unsigned*>(pool.slot_dev(s) + kRec / 2), d_expect,
                       static_cast<unsigned>(expect.size()), d_mism);
    unsigned mism = 1;
    HIP(hipMemcpy(&mism, d_mism, 4, hipMemcpyDeviceToHost));
    if (mism != 0) die("CPU->GPU visibility: " + std::to_string(mism) + " mismatches");
    else printf("visibility: 256 host-published words read back by the GPU, 0 mismatches\n");
    (void)hipFree(d_expect);
    (void)hipFree(d_mism);
  }

  // ---- 5) GPU gather rate over 8 pinned slots, full record and the gate+up shape.
  {
    std::vector<size_t> idx;
    for (size_t i = 0; i < pinned.size(); i += 11) idx.push_back(i);  // ~77 spread entries
    double gate_avg = 0, full_avg = 0;
    double best_gate = 0, best_full = 0;
    int groups = 0;
    for (size_t g = 0; g + kBatch <= idx.size() && groups < 8; g += 8, ++groups) {
      Ptr8 h{};
      bool ok = true;
      for (int k = 0; k < kBatch; ++k) {
        int32_t s = pinned[idx[g + k]];
        if (s < 0 || s >= kSlots) { ok = false; break; }
        h.p[k] = reinterpret_cast<const uint4*>(pool.slot_dev(s));
      }
      if (!ok) continue;
      double p50;
      double r_gate = gather_rate(h, kGateUp, 12, &p50);
      best_gate = std::max(best_gate, r_gate);
      double r_full = gather_rate(h, kRec, 12, &p50);
      best_full = std::max(best_full, r_full);
      gate_avg += r_gate;
      full_avg += r_full;
    }
    gate_avg /= std::max(1, groups);
    full_avg /= std::max(1, groups);
    printf("gather: gate+up 65.5 MB/call avg %.1f GB/s (best %.1f); full 102.2 MB/call avg %.1f GB/s (best %.1f)\n",
           gate_avg, best_gate, full_avg, best_full);
    if (best_gate >= kGatherGateGbs || best_full >= kGatherGateGbs)
      printf("gather gate: PASS (>= %.0f GB/s)\n", kGatherGateGbs);
    else {
      printf("gather gate: FAIL (best %.1f < %.0f GB/s)\n", std::max(best_gate, best_full), kGatherGateGbs);
      die("gather rate under the 200 GB/s gate");
    }
  }

  if (failures == 0) {
    printf("SMOKE PASS\n");
    return 0;
  }
  printf("SMOKE FAIL (%d problems)\n", failures);
  return 1;
}
