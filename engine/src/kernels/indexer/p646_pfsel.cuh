// p646_pfsel.cuh — P646 idx_pf_sel: the prefill sampled-bound selection's two row kernels in P641's form — exact counts
// of 11-bit key prefixes (then the threshold prefix's next 11 bits, then the last 10, while it has more than a cap of
// members), keys read with 4 uint4 a thread in flight — instead of the base's radix over 8-bit digits of key64 (a
// __match_any_sync and both key and pool arrays per pass, 4–6 passes over global memory):
//   k_t0s   T0 = the lower edge of the threshold prefix of the sample's 512th key (a prefix with ≤ 32 members, or all 32
//           bits) — a lower bound of the row's 512th key64 as the base's T0 (≥ 512 sample keys are ≥ it), so the
//           candidates ⊇ the row's top 512 (a few more than the base's when the prefix has members below the 512th);
//           the sample's keys ≥ T0 appended (P642) as the base
//   k_csels the exact top K of the candidates: keys above the threshold prefix, the rest of the K from its members by the
//           base's radix on key64 (higher score, then lower pool); > 2048 members sharing all 32 bits: the base's radix
//           over every candidate; sorted by pool (bitonic) — the base's list, the same bits
// Included by indexer.cu inside its anonymous namespace after p641.
#pragma once

namespace p646 {

constexpr int kNT = 512;
constexpr int kCapT = 32;    // k_t0s: threshold prefix members at most (else refined)
constexpr int kCapC = 2048;  // k_csels: members collected at most (else refined)
static_assert(kNT == kIdxList, "one list entry a thread");

struct Lv {
  int hist[2048];
  int wsum[kNT / 32];
  int dsel, dneed, dcnt;
};

// keys kr[0, n) visited with 4 uint4 a thread in flight (kr 16-byte aligned)
template <class F>
__device__ __forceinline__ void each_key(const uint32_t* __restrict__ kr, int n, F&& f) {
  constexpr int U = 4;
  const int tid = threadIdx.x, n4 = n >> 2;
  const uint4* kr4 = reinterpret_cast<const uint4*>(kr);
  for (int v0 = tid; v0 < n4; v0 += U * kNT) {
    uint4 x[U];
#pragma unroll
    for (int u = 0; u < U; u++) x[u] = v0 + u * kNT < n4 ? __ldg(kr4 + v0 + u * kNT) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int v = v0 + u * kNT;
      if (v < n4) f(4 * v, x[u].x), f(4 * v + 1, x[u].y), f(4 * v + 2, x[u].z), f(4 * v + 3, x[u].w);
    }
  }
  if (tid == 0)
    for (int i = 4 * n4; i < n; i++) f(i, kr[i]);
}

// P641's levels: P = the top hb bits of the K-th largest key (okey), need = how many keys with that prefix are among
// the top K, dcnt = how many keys have it; refined while dcnt > cap and hb < 32
__device__ void levels(const uint32_t* __restrict__ kr, int n, int K, int cap, Lv& sh, uint32_t& P, int& hb, int& need,
                       int& dcnt) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  P = 0, hb = 0, need = K, dcnt = 0;
  for (;;) {
    const int wd = hb < 22 ? 11 : 10, sh_ = 32 - hb - wd, nb = 1 << wd;
    for (int i = tid; i < 2048; i += kNT) sh.hist[i] = 0;
    __syncthreads();
    const uint32_t Pc = P;
    const int hbc = hb;
    each_key(kr, n, [&](int, uint32_t k) {
      if (hbc == 0 || (k >> (32 - hbc)) == Pc) atomicAdd(&sh.hist[(k >> sh_) & (nb - 1)], 1);
    });
    __syncthreads();
    int hv[4], s = 0;  // thread t owns digits nb − 1 − 4t … nb − 4 − 4t
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = nb - 1 - 4 * tid - j;
      hv[j] = d >= 0 ? sh.hist[d] : 0;
      s += hv[j];
    }
    int x = s;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) sh.wsum[w] = x;
    __syncthreads();
    int above = x - s;
    for (int j = 0; j < w; j++) above += sh.wsum[j];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (above < need && above + hv[j] >= need) sh.dsel = nb - 1 - 4 * tid - j, sh.dneed = need - above, sh.dcnt = hv[j];
      above += hv[j];
    }
    __syncthreads();
    P = hb == 0 ? uint32_t(sh.dsel) : (P << wd) | uint32_t(sh.dsel);
    hb += wd, need = sh.dneed, dcnt = sh.dcnt;
    __syncthreads();
    if (dcnt <= cap || hb == 32) break;
  }
}

// sample keys Lk [rows][ldl] → T0 [rows] (and with app: the sample's keys ≥ T0 appended, cnt = their number; else cnt 0)
__global__ void __launch_bounds__(kNT) k_t0s(const uint32_t* __restrict__ Lk, int ldl, const IdxSeq* __restrict__ seqs,
                                             int B, int r0, IdxCache c, int st, uint64_t* __restrict__ T0,
                                             int* __restrict__ cnt, uint32_t* __restrict__ ck, int* __restrict__ cg,
                                             long cand_ld, int app) {
  __shared__ Lv sh;
  __shared__ int nap;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int n = sample_count(ul, st);
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  uint32_t lo = 0;  // T0 = lo << 32
  if (n > kIdxTop) {
    uint32_t P;
    int hb, need, dcnt;
    levels(kr, n, kIdxTop, kCapT, sh, P, hb, need, dcnt);
    lo = hb == 32 ? P : P << (32 - hb);
  }
  if (tid == 0) T0[blockIdx.x] = uint64_t(lo) << 32, nap = 0;
  if (!app) {
    if (tid == 0) cnt[blockIdx.x] = 0;
    return;
  }
  __syncthreads();
  uint32_t* ko = ck + (size_t)blockIdx.x * cand_ld;
  int* go = cg + (size_t)blockIdx.x * cand_ld;
  for (int b0 = 0; b0 < n; b0 += kNT) {
    const int i = b0 + tid;
    const uint32_t k = i < n ? kr[i] : 0u;
    const bool keep = i < n && k >= lo;
    const unsigned bal = __ballot_sync(kFull, keep);
    int at = 0;
    if (lane == 0 && bal) at = atomicAdd(&nap, __popc(bal));
    at = __shfl_sync(kFull, at, 0);
    if (keep) {
      const int o = at + __popc(bal & ((1u << lane) - 1));
      ko[o] = k, go[o] = idx_global(sample_lg(i, st), c.rank, c.nrank);
    }
  }
  (void)w;
  __syncthreads();
  if (tid == 0) cnt[blockIdx.x] = nap;
}

// candidates ck / cg [rows][ld] (cnt each) → the top K = min(512, local pools) by key64, sorted by g → list
__global__ void __launch_bounds__(kNT) k_csels(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long ld,
                                               const int* __restrict__ cnt, const IdxSeq* __restrict__ seqs, int B,
                                               int r0, IdxCache c, IdxCand* __restrict__ out) {
  __shared__ Lv sh;
  __shared__ RadixSh rsh;
  __shared__ uint32_t sk[kIdxList];
  __shared__ int sg[kIdxList];
  __shared__ uint32_t mk[kCapC];
  __shared__ int mg[kCapC];
  __shared__ int nsel, nmem;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int K = min(kIdxTop, ul), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  if (tid == 0) nsel = 0, nmem = 0;
  __syncthreads();
  if (cn <= K) {  // every candidate (cn = K: the base's T = 0)
    for (int i = tid; i < cn; i += kNT) sk[i] = kr[i], sg[i] = gr[i];
    if (tid == 0) nsel = cn;
  } else {
    uint32_t P;
    int hb, need, dcnt;
    levels(kr, cn, K, kCapC, sh, P, hb, need, dcnt);
    if (dcnt <= kCapC) {  // keys above the prefix; its members collected
      const int shp = 32 - hb;
      each_key(kr, cn, [&](int i, uint32_t k) {
        const uint32_t pk = shp == 0 ? k : k >> shp;
        if (pk > P) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = k, sg[at] = __ldg(gr + i);
        } else if (pk == P) {
          const int at = atomicAdd(&nmem, 1);
          mk[at] = k, mg[at] = __ldg(gr + i);
        }
      });
      __syncthreads();
      auto kof = [&](int i) { return mk[i]; };
      auto gof = [&](int i) { return mg[i]; };
      const uint64_t T = dcnt > need ? radix_kth(kof, dcnt, gof, need, rsh) : 0;
      for (int i = tid; i < dcnt; i += kNT)
        if (key64(mk[i], mg[i]) >= T) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = mk[i], sg[at] = mg[i];
        }
    } else {  // > kCapC candidates equal the K-th key in all 32 bits: the base's radix over every candidate
      auto kof = [=](int i) { return kr[i]; };
      auto gof = [=](int i) { return gr[i]; };
      const uint64_t T = radix_kth(kof, cn, gof, K, rsh);
      for (int i = tid; i < cn; i += kNT) {
        const uint32_t k = kr[i];
        const int g = gr[i];
        if (key64(k, g) >= T) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = k, sg[at] = g;
        }
      }
    }
  }
  __syncthreads();
  for (int i = nsel + tid; i < kIdxList; i += kNT) sk[i] = 0, sg[i] = INT_MAX;  // nsel = K
  __syncthreads();
  for (int k = 2; k <= kIdxList; k <<= 1)  // ascending g (one element a thread)
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int i = tid, ixj = i ^ j;
      if (ixj > i) {
        const bool up = (i & k) == 0;
        const int a = sg[i], b = sg[ixj];
        if ((a > b) == up) {
          sg[i] = b, sg[ixj] = a;
          const uint32_t t = sk[i];
          sk[i] = sk[ixj], sk[ixj] = t;
        }
      }
      __syncthreads();
    }
  IdxCand* o = out + (size_t)blockIdx.x * kIdxList;
  o[tid] = tid < K ? IdxCand{sk[tid], sg[tid]} : IdxCand{0u, INT_MAX};
}

}  // namespace p646
