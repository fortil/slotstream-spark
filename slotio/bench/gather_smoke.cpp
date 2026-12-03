// H1.2 acceptance smoke for the gpualloc shim on the AMD target (plan v2, step 2), over the
// real Mix B artifact with SLOTIO_BACKEND=hip:
//   1. a VmmHostNuma pool (reserved window + MAP_FIXED chunks + hipHostRegister(Mapped)),
//   2. a warm-up fill and then two complete pool turnovers (2,520 fresh records through 840
//      slots) with zero errors, byte-verified records, and evicted map entries back at -1,
//   3. 1,000 transactional ensures with injected one-shot read faults at varying depths: a
//      failed call publishes nothing; live pins of an in-flight generation survive intact,
//   4. CPU->GPU visibility including a two-flip coherence check (CPU writes A, GPU reads A,
//      CPU writes B, GPU reads B) with a checked-words counter so a dead launch cannot pass,
//   5. the GPU gather rate of the 8-expert group, rotating over pinned slot groups with the
//      HIP calls outside the timed window, every launch checked, and the XOR of each read
//      verified against the host; the gate is the median-across-groups rate >= 200 GB/s
//      (SK-A2 measured 216.1 on the same mechanism with a 4-bit pool; the untuned 6-bit
//      Triton kernel measured 75.2 GB/s with compute included).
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
// per 1 GiB chunk. gate piece through up biases ends at 8,519,680 B (the plan's gate+up shape,
// 8.52 MB x 8 = 68.16 MB/call); the full record is 12,779,520 B.
constexpr uint64_t kRec = 12'779'520;
constexpr uint64_t kGateUp = 8'519'680;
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
  explicit Verifier(const File& f) : file(f) {
    buf = static_cast<uint8_t*>(aligned_alloc(4096, kRec));
    if (!buf) throw std::bad_alloc();
  }
  ~Verifier() { free(buf); }
  bool record(int flat, const uint8_t* slot) const {
    off_t off = static_cast<off_t>(flat) * static_cast<off_t>(kRec);
    size_t done = 0;
    while (done < kRec) {
      ssize_t got = pread(file.fd(), buf + done, kRec - done, off + static_cast<off_t>(done));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) {
        die("pread of flat record " + std::to_string(flat));
        return false;
      }
      done += static_cast<size_t>(got);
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

__global__ void gather_kernel(Ptr8 g, unsigned words_limit, unsigned* out) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long total = words_limit * static_cast<unsigned long long>(kBatch);
  unsigned acc = 0;
  if (i < total) {
    unsigned rec = static_cast<unsigned>(i / words_limit);
    unsigned off = i % words_limit;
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

// reads `n` words at `p`, counts mismatches and counts checked words so a silently dead launch
// cannot look like a pass
__global__ void vis_kernel(const unsigned* p, const unsigned* expect, unsigned n, unsigned* mism,
                           unsigned* checked) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    atomicAdd(checked, 1u);
    if (p[i] != expect[i]) atomicAdd(mism, 1u);
  }
}

struct GatherSample {
  double median_gbs = 0, min_gbs = 0, max_gbs = 0;
  bool xor_ok = true;
};

// Measures one gather shape with sustained sweeps: one sweep launches every group once (each
// group reads 8 different slots), and each timed block runs `sweeps_per_block` sweeps back to
// back, so a block moves groups x 8 x bytes_limit of rotating working set - gigabytes, far past
// the iGPU cache, in one continuous burst (the SK-A2 methodology; short 0.5 ms bursts never
// raise the iGPU clock and report misleading rates). hipGetLastError follows every launch and
// every group's device XOR is verified against the host.
GatherSample gather_rate(const std::vector<Ptr8>& groups, uint64_t bytes_limit, int blocks,
                         int sweeps_per_block, const Pool& pool,
                         const std::vector<std::vector<int32_t>>& group_slots) {
  size_t G = groups.size();
  unsigned words_limit = static_cast<unsigned>(bytes_limit / 16);
  unsigned long long total = words_limit * static_cast<unsigned long long>(kBatch);
  unsigned grid = static_cast<unsigned>((total + 255) / 256);
  unsigned* d_out = nullptr;
  HIP(hipMalloc(&d_out, grid * G * 4));
  std::vector<unsigned> h_out(size_t(grid) * G);
  hipEvent_t t0, t1;
  HIP(hipEventCreate(&t0));
  HIP(hipEventCreate(&t1));
  auto launch_sweep = [&] {
    for (size_t g = 0; g < G; ++g) {
      gather_kernel<<<dim3(grid), dim3(256)>>>(groups[g], words_limit, d_out + g * grid);
      HIP(hipGetLastError());
    }
  };
  double bytes_per_sweep = static_cast<double>(bytes_limit) * kBatch * static_cast<double>(G);
  GatherSample s;
  s.min_gbs = 1e30;
  HIP(hipMemset(d_out, 0, size_t(grid) * G * 4));
  HIP(hipDeviceSynchronize());
  for (int i = 0; i < 2; ++i) {  // raise the clocks before anything is timed
    launch_sweep();
  }
  HIP(hipDeviceSynchronize());
  std::vector<double> block_gbs;
  for (int b = 0; b < blocks; ++b) {
    HIP(hipEventRecord(t0, nullptr));
    for (int i = 0; i < sweeps_per_block; ++i) launch_sweep();
    HIP(hipEventRecord(t1, nullptr));
    HIP(hipEventSynchronize(t1));
    float el = 0;
    HIP(hipEventElapsedTime(&el, t0, t1));
    if (el <= 0) die("gather timing returned a non-positive elapsed time");
    block_gbs.push_back(bytes_per_sweep * sweeps_per_block / (el * 1e-3) / 1e9);
  }
  HIP(hipMemcpy(h_out.data(), d_out, size_t(grid) * G * 4, hipMemcpyDeviceToHost));
  for (size_t g = 0; g < G; ++g) {
    unsigned expect = 0;
    for (int k = 0; k < kBatch; ++k) {
      const uint8_t* base = pool.slot_host(group_slots[g][k]);
      size_t words = bytes_limit / 4;
      for (size_t w = 0; w < words; ++w) expect ^= reinterpret_cast<const unsigned*>(base)[w];
    }
    unsigned dev_xor = 0;
    for (size_t i = size_t(grid) * g; i < size_t(grid) * (g + 1); ++i) dev_xor ^= h_out[i];
    if (dev_xor != expect) {
      die("gather XOR mismatch on group " + std::to_string(g));
      s.xor_ok = false;
    }
  }
  (void)hipFree(d_out);
  (void)hipEventDestroy(t0);
  (void)hipEventDestroy(t1);
  std::sort(block_gbs.begin(), block_gbs.end());
  if (!block_gbs.empty()) {
    s.median_gbs = block_gbs[block_gbs.size() / 2];
    s.min_gbs = block_gbs.front();
    s.max_gbs = block_gbs.back();
  }
  return s;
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

struct TurnoverSeg {
  int layer;
  int base;
  int count;
};

std::vector<int32_t> ids_of(const TurnoverSeg& s) {
  std::vector<int32_t> v(static_cast<size_t>(s.count));
  for (int i = 0; i < s.count; ++i) v[static_cast<size_t>(i)] = static_cast<int32_t>(s.base + i);
  return v;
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

  std::vector<int32_t> all(kExperts);
  for (int e = 0; e < kExperts; ++e) all[e] = e;
  std::vector<int32_t> rest(kSlots - kExperts * 2);
  for (size_t i = 0; i < rest.size(); ++i) rest[i] = static_cast<int32_t>(i);
  uint64_t gen = 1;
  std::vector<int> slot_writes(kSlots, 0);  // how many records each slot has received
  auto call = [&](int layer, const std::vector<int32_t>& ids, bool verify) {
    auto s = ensure_and_check(en, pool, verifier, layer, ids, gen++, verify);
    for (int32_t sl : s) slot_writes[static_cast<size_t>(sl)]++;
    progress = gen;  // the bytes are already verified: retire this call's pins before the next call
    return s;
  };

  // ---- 1) warm-up fill of all 840 slots, then two COMPLETE turnovers (2,520 records total).
  call(0, all, true);
  call(1, all, true);
  call(2, rest, true);
  // turnover A: layers 3,4 full and layer 5 ids 0..263 -> every one of the 840 slots replaced
  call(3, all, true);
  call(4, all, true);
  call(5, ids_of({5, 0, 264}), true);
  for (auto [l, e] : std::vector<std::pair<int, int>>{{0, 5}, {1, 100}, {2, 200}}) {
    if (pool.map_host()[l * kExperts + e] != -1) {
      die("evicted entry layer " + std::to_string(l) + " expert " + std::to_string(e) + " not unmapped");
    }
  }
  // turnover B: layer 5 ids 264..287, layer 6 full, layer 7 full, layer 8 ids 0..239
  call(5, ids_of({5, 264, 24}), true);
  call(6, all, true);
  call(7, all, true);
  call(8, ids_of({8, 0, 240}), true);
  int still_mapped = 0;
  for (int L : {0, 1, 2, 3, 4}) {  // warm-up AND turnover-A records must all be gone now
    for (int e = 0; e < kExperts; ++e) still_mapped += pool.map_host()[L * kExperts + e] >= 0;
  }
  for (int e = 0; e < 264; ++e) still_mapped += pool.map_host()[5 * kExperts + e] >= 0;
  if (still_mapped != 0) die(std::to_string(still_mapped) + " records were never evicted");
  for (size_t s = 0; s < slot_writes.size(); ++s) {
    if (slot_writes[s] < 3) die("slot " + std::to_string(s) + " written only " +
                                std::to_string(slot_writes[s]) + " times across warm-up + two turnovers");
  }
  printf("flips: warm-up + two complete turnovers (2,520 records), byte-exact, "
         "every slot written >= 3 times, all turnovers-A records evicted\n");

  // ---- 2) 1,000 ensures with a one-shot injected fault every fifth call.
  // Fresh windows make every call a miss (the fault really fires); the dedicated mixed
  // hit+miss scenario above covers the resident-hit path. The fault depth varies (it can hit mid-batch, after some
  // records already landed in victim slots), flt->fired() is checked, and on odd-fault
  // iterations the previous generation's pins are kept alive to prove a fault restores them.
  int fault_ok = 0, plain_ok = 0, verified_records = 0;
  auto map_snapshot = [](const Pool& pool, const std::vector<int32_t>& ids, int layer) {
    std::vector<int32_t> s(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) s[i] = pool.map_host()[layer * kExperts + ids[i]];
    return s;
  };
  // dedicated mixed hit+miss fault: four resident records (hits, pinned by the ensure) must
  // come through an injected fault untouched while the four fresh ids stay unpublished
  {
    int L = 12;
    std::vector<int32_t> hot = {0, 1, 2, 3};
    call(L, hot, true);
    auto hot_before = map_snapshot(pool, hot, L);
    std::vector<int32_t> batch = hot;
    for (int k = 0; k < 4; ++k) batch.push_back(static_cast<int32_t>(100 + k));
    auto flt = std::make_shared<ReadFault>(3);  // mid-batch
    reader.set_fault(flt);
    bool threw = false;
    try {
      en.ensure(L, batch.data(), batch.size(), gen);
    } catch (const IoError&) {
      threw = true;
    }
    ++gen;
    if (!threw || !flt->fired()) die("mixed-batch fault did not fire");
    if (map_snapshot(pool, hot, L) != hot_before) die("mixed-batch fault disturbed resident hits");
    for (int k = 0; k < 4; ++k)
      if (pool.map_host()[L * kExperts + 100 + k] != -1) die("mixed-batch fault published a fresh id");
    ensure_and_check(en, pool, verifier, L, batch, gen++, true);  // verify the retried bytes too
    progress = gen;
    printf("mixed fault: 4 resident hits untouched, 4 fresh ids unpublished, retry ok\n");
  }
  bool live_pins = false;
  for (int it = 0; it < kFaultIters; ++it) {
    int layer = 10 + (it % (kLayers - 10));
    int base = (it / (kLayers - 10)) * kBatch;
    if (base + kBatch > kExperts) die("fault loop ran out of fresh experts");
    std::vector<int32_t> ids(kBatch);
    for (int k = 0; k < kBatch; ++k) ids[k] = static_cast<int32_t>(base + k);
    if (it % 5 == 4) {
      // every fault here carries live pins: the preceding iteration always skips the progress
      // advance, so its pins are still alive at entry and the fault must restore them exactly
      Pins::Snapshot pins_before = en.pins().snapshot();
      auto map_before = map_snapshot(pool, ids, layer);
      auto flt = std::make_shared<ReadFault>(it % kBatch);  // depth varies: may fail after some landed
      reader.set_fault(flt);
      bool threw = false;
      try {
        en.ensure(layer, ids.data(), ids.size(), gen);
      } catch (const IoError&) {
        threw = true;
      }
      if (!threw) die("faulted ensure at iter " + std::to_string(it) + " did not throw IoError");
      if (!flt->fired()) die("fault at iter " + std::to_string(it) + " never fired");
      Pins::Snapshot pins_after = en.pins().snapshot();
      if (live_pins) {
        if (pins_after.count != pins_before.count || pins_after.gen != pins_before.gen)
          die("live pins not restored after faulted ensure at iter " + std::to_string(it));
      } else {
        die("unexpected pin state after faulted ensure at iter " + std::to_string(it));  // unreachable today
      }
      if (map_snapshot(pool, ids, layer) != map_before)
        die("faulted ensure published ids at iter " + std::to_string(it));
      // one-shot fault: a retry of the same fresh ids (still all misses - the failed call
      // published nothing) must now succeed
      std::vector<int32_t> retry(ids.begin(), ids.begin() + kBatch / 2);
      for (int k = 0; k < kBatch / 2; ++k) retry.push_back(static_cast<int32_t>(base + kBatch + k));
      ensure_and_check(en, pool, verifier, layer, retry, it % 50 == 4 ? gen : gen, it % 50 == 4);
      if (it % 50 == 4) verified_records += kBatch;
      ++gen;
      progress = gen;
      live_pins = false;
      ++fault_ok;
    } else {
      ensure_and_check(en, pool, verifier, layer, ids, gen, it % 50 == 0);
      if (it % 50 == 0) verified_records += kBatch;
      ++gen;
      live_pins = it % 5 == 3;  // the next call is a fault: hold these pins alive through it
      if (!live_pins) progress = gen;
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

  // ---- 4) CPU->GPU visibility with a two-flip coherence check (SK-A2 pattern) and a checked
  // counter, so a silently dead launch cannot pass.
  {
    int32_t s = pinned[3];
    auto* host = reinterpret_cast<unsigned*>(pool.slot_host(s) + kRec / 2);
    unsigned *d_expect, *d_mism, *d_checked;
    HIP(hipMalloc(&d_expect, 256 * 4));
    HIP(hipMalloc(&d_mism, 4));
    HIP(hipMalloc(&d_checked, 4));
    auto flip = [&](unsigned salt, const char* tag) {
      std::vector<unsigned> expect(256);
      for (unsigned i = 0; i < expect.size(); ++i) expect[i] = 0x9e3779b9u * (i + 1) ^ salt;
      memcpy(host, expect.data(), expect.size() * 4);
      HIP(hipMemset(d_mism, 0, 4));
      HIP(hipMemset(d_checked, 0, 4));
      HIP(hipMemcpy(d_expect, expect.data(), expect.size() * 4, hipMemcpyHostToDevice));
      vis_kernel<<<dim3(1), dim3(256)>>>(
          reinterpret_cast<const unsigned*>(pool.slot_dev(s) + kRec / 2), d_expect, 256u, d_mism, d_checked);
      HIP(hipGetLastError());
      unsigned mism = 1, checked = 0;
      HIP(hipMemcpy(&mism, d_mism, 4, hipMemcpyDeviceToHost));
      HIP(hipMemcpy(&checked, d_checked, 4, hipMemcpyDeviceToHost));
      if (checked != 256u) die("visibility flip only checked " + std::to_string(checked) + " words");
      if (mism != 0) die(std::string(tag) + ": " + std::to_string(mism) + " visibility mismatches");
    };
    flip(0, "flip A");
    flip(0x5a5a5a5au, "flip B");  // CPU overwrote after the GPU read A; the GPU must see B
    printf("visibility: two CPU->GPU coherence flips over 256 words each, 0 mismatches\n");
    (void)hipFree(d_expect);
    (void)hipFree(d_mism);
    (void)hipFree(d_checked);
  }

  // ---- 5) GPU gather rate over pinned slot groups, rotated per repetition.
  {
    std::vector<Ptr8> groups;
    std::vector<std::vector<int32_t>> group_slots;
    for (size_t base = 0; base + kBatch <= pinned.size() && groups.size() < 8; base += 105) {
      Ptr8 h{};
      bool ok = true;
      std::vector<int32_t> slots;
      for (int k = 0; k < kBatch; ++k) {
        int32_t sl = pinned[base + static_cast<size_t>(k)];
        if (sl < 0 || sl >= kSlots) { ok = false; break; }
        h.p[k] = reinterpret_cast<const uint4*>(pool.slot_dev(sl));
        slots.push_back(sl);
      }
      if (ok) {
        groups.push_back(h);
        group_slots.push_back(slots);
      }
    }
    GatherSample gate = gather_rate(groups, kGateUp, 8, 5, pool, group_slots);
    GatherSample full = gather_rate(groups, kRec, 8, 5, pool, group_slots);
    printf("gather: gate+up 68.2 MB/call median-of-blocks %.1f GB/s (min %.1f, max %.1f); "
           "full 102.2 MB/call median %.1f GB/s (min %.1f, max %.1f)\n",
           gate.median_gbs, gate.min_gbs, gate.max_gbs, full.median_gbs, full.min_gbs, full.max_gbs);
    if (!gate.xor_ok || !full.xor_ok) die("gather XOR verification failed");
    double median = std::min(gate.median_gbs, full.median_gbs);
    if (median >= kGatherGateGbs)
      printf("gather gate: PASS (median %.1f >= %.0f GB/s)\n", median, kGatherGateGbs);
    else {
      printf("gather gate: FAIL (median %.1f < %.0f GB/s)\n", median, kGatherGateGbs);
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
