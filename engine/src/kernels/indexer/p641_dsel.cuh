// p641_dsel.cuh — P641 idx_dec_sel: decode / verify idx_select (not prefill) as two launches — scores as order keys
// (P640's kernel, mode 1 at stride 1: okey at the local index, several 256-pool rounds a CTA), then one CTA a row
// selecting from those keys — instead of fp32 scores, a radix top-512 per 8192-pool chunk and a merge tree of 8-way
// merges (1M context: 16 chunk selections + 2 merge launches). Included by indexer.cu inside its anonymous namespace.
//
// The selection (one CTA a row, the row's keys read from L2 2–3 times): the exact count of the keys per 11-bit prefix
// (2048 bins, then the threshold bin's next 11 bits, then the last 10, while the threshold prefix still has more than
// kCap members); keys above the threshold prefix are selected, its members (≤ kCap) collected and the rest of the 512
// taken from them by the base's radix rule (key64 = okey << 32 | ~g: higher score, then lower pool); exact ties beyond
// kCap at the full 32 bits: the lowest pools first, in index order. Sorted by g (bitonic) → the base's list, the same
// bits (selection is exact: the same set, the same order, the same keys).
#pragma once

namespace p641 {

constexpr int kNT = 512, kCap = 3072;

struct Sh {
  int hist[2048];
  uint32_t sk[kIdxList];
  int sg[kIdxList];
  uint32_t ck[kCap];
  int cg[kCap];
  int wsum[kNT / 32];
  int nsel, ncand, dsel, dneed, dcnt;
  RadixSh rsh;
};

// rows' keys Lk [rows][ldl] (local index, okey) → cand lists out [rows][512] (g ascending); cap ≤ kCap (tests: less).
// kHist (P645): the first level's counts are the score pass's gh [rows][2048], and the key passes load 4 uint4 a thread
// ahead (the same counts, the same members: the lists do not depend on the order keys are visited in).
template <bool PDL = false, bool kHist = false>
__global__ void __launch_bounds__(kNT) k_dsel(const uint32_t* __restrict__ Lk, int ldl,
                                              const IdxSeq* __restrict__ seqs, int B, int r0, IdxCache c,
                                              IdxCand* __restrict__ out, int cap, const int* __restrict__ gh) {
  pdl_enter<PDL>();
  __shared__ Sh sh;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int si = find_seq(seqs, B, r);
  const int ul = si < 0 ? 0 : row_local(seqs[si].pos0 + r - seqs[si].row0, c.rank, c.nrank);
  const int rank = c.rank, nrank = c.nrank;
  IdxCand* o = out + (size_t)blockIdx.x * kIdxList;
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  if (ul <= kIdxTop) {  // every local pool (none for rows whose pools all fit the top: idx_merge lists their tokens)
    for (int i = tid; i < ul; i += kNT) o[i] = {kr[i], idx_global(i, rank, nrank)};
    list_tail(o, ul);
    return;
  }
  const int n4 = ul >> 2;  // whole uint4s; the rest (< 4) by thread 0
  auto each = [&](auto&& f) {
    constexpr int U = kHist ? 4 : 1;  // uint4s a thread in flight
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
      for (int i = 4 * n4; i < ul; i++) f(i, kr[i]);
  };

  // threshold prefix: P = the top hb bits of the 512th key; need = how many of its members are selected
  uint32_t P = 0;
  int hb = 0, need = kIdxTop, dcnt = 0;
  for (;;) {
    const int wd = hb < 22 ? 11 : 10, sh_ = 32 - hb - wd, nb = 1 << wd;
    if (kHist && hb == 0) {  // P645: the score pass counted the first level
      for (int i = tid; i < 2048; i += kNT) sh.hist[i] = __ldg(gh + (size_t)blockIdx.x * 2048 + i);
    } else {
      for (int i = tid; i < 2048; i += kNT) sh.hist[i] = 0;
      __syncthreads();
      each([&](int, uint32_t k) {
        if (hb == 0 || (k >> (32 - hb)) == P) atomicAdd(&sh.hist[(k >> sh_) & (nb - 1)], 1);
      });
    }
    __syncthreads();
    // from the top digit down: thread t owns digits nb − 1 − 4t … nb − 4 − 4t (none when 4t ≥ nb)
    int hv[4], s = 0;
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

  // selected: keys above the prefix; collected: its members (when ≤ kCap)
  if (tid == 0) sh.nsel = 0, sh.ncand = 0;
  __syncthreads();
  const bool fits = dcnt <= cap;
  const int shp = 32 - hb;
  each([&](int i, uint32_t k) {
    const uint32_t pk = shp == 0 ? k : k >> shp;
    if (pk > P) {
      const int at = atomicAdd(&sh.nsel, 1);
      sh.sk[at] = k, sh.sg[at] = idx_global(i, rank, nrank);
    } else if (pk == P && fits) {
      const int at = atomicAdd(&sh.ncand, 1);
      sh.ck[at] = k, sh.cg[at] = idx_global(i, rank, nrank);
    }
  });
  __syncthreads();
  if (fits) {
    auto kof = [&](int i) { return sh.ck[i]; };
    auto gof = [&](int i) { return sh.cg[i]; };
    const uint64_t T = dcnt > need ? radix_kth(kof, dcnt, gof, need, sh.rsh) : 0;
    for (int i = tid; i < dcnt; i += kNT)
      if (key64(sh.ck[i], sh.cg[i]) >= T) {
        const int at = atomicAdd(&sh.nsel, 1);
        sh.sk[at] = sh.ck[i], sh.sg[at] = sh.cg[i];
      }
  } else {  // > cap keys equal to P (all 32 bits): the lowest pools of them, in index order
    int b0 = 0, left = need;
    while (left > 0 && b0 < ul) {
      const int i = b0 + tid;
      const bool m = i < ul && kr[i] == P;
      const unsigned bal = __ballot_sync(kFull, m);
      if (lane == 0) sh.wsum[w] = __popc(bal);
      __syncthreads();
      int before = 0, tot = 0;
      for (int j = 0; j < kNT / 32; j++) before += j < w ? sh.wsum[j] : 0, tot += sh.wsum[j];
      const int pos = before + __popc(bal & ((1u << lane) - 1));
      if (m && pos < left) {
        const int at = atomicAdd(&sh.nsel, 1);
        sh.sk[at] = P, sh.sg[at] = idx_global(i, rank, nrank);
      }
      left -= min(tot, left), b0 += kNT;
      __syncthreads();
    }
  }
  __syncthreads();
  // the 512 selected (unordered) → ascending g
  for (int k = 2; k <= kIdxList; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int i = tid, ixj = i ^ j;
      if (ixj > i) {
        const bool up = (i & k) == 0;
        const int a = sh.sg[i], b = sh.sg[ixj];
        if ((a > b) == up) {
          sh.sg[i] = b, sh.sg[ixj] = a;
          const uint32_t tk = sh.sk[i];
          sh.sk[i] = sh.sk[ixj], sh.sk[ixj] = tk;
        }
      }
      __syncthreads();
    }
  o[tid] = {sh.sk[tid], sh.sg[tid]};
}

}  // namespace p641
