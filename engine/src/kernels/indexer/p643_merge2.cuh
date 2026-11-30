// p643_merge2.cuh — P643 idx_merge2: idx_merge for nrank ≤ 2 — k_merge<true>'s algorithm (the same radix threshold on
// key64, the same per-list prefixes and lower-bound positions, the same token list) on 256 threads with the two
// lists' 10 KiB in shared memory (k_merge holds room for 8 lists: 41 KiB, 512 threads → ~2 rows an SM) — so ~6 rows an
// SM overlap their loads and 8 KiB token-row stores; whole-row int4 stores for the short rows. The same bits.
// Included by indexer.cu inside its anonymous namespace.
#pragma once

namespace p643 {

constexpr int kNT = 256;

template <bool PDL = false>
__global__ void __launch_bounds__(kNT) k_merge2(const IdxCand* __restrict__ in, long ls, int nin,
                                                const IdxSeq* __restrict__ seqs, int B, int* __restrict__ idx,
                                                int* __restrict__ cntout) {
  pdl_enter<PDL>();
  __shared__ uint32_t sk[2 * kIdxList];
  __shared__ int sg[2 * kIdxList];
  __shared__ short pre[2][kIdxList + 1];
  __shared__ int cnt[2];
  __shared__ RadixSh sh;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int si = find_seq(seqs, B, row);
  const int p = si < 0 ? -1 : seqs[si].pos0 + row - seqs[si].row0;
  const int U = p < 0 ? 0 : (p + 1) / kIdxPool;
  int* orow = idx + (size_t)row * kIdxLd;
  if (U <= kIdxTop) {  // every token 0 … p (none when the row is padding)
    for (int v = tid; v < kIdxLd / 4; v += kNT) {
      int4 o;
      const int i = 4 * v;
      o.x = i <= p ? i : -1, o.y = i + 1 <= p ? i + 1 : -1, o.z = i + 2 <= p ? i + 2 : -1, o.w = i + 3 <= p ? i + 3 : -1;
      reinterpret_cast<int4*>(orow)[v] = o;
    }
    if (tid == 0) cntout[row] = p + 1;
    return;
  }
  const int nl = min(2, nin);
  if (tid < 2) cnt[tid] = tid < nl ? list_count(in + row * kIdxList + tid * ls) : 0;
  __syncthreads();
  for (int i = tid; i < 2 * kIdxList; i += kNT) {
    const int li = i / kIdxList, j = i % kIdxList;
    if (li < nl && j < cnt[li]) {
      const IdxCand e = in[row * kIdxList + li * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  const int total = cnt[0] + cnt[1];
  const int K = min(kIdxTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = total > K ? radix_kth(kof, nl * kIdxList, gof, K, sh) : 0;
  if (w < nl) {  // per-list exclusive prefix of the selected (warp per list, 16 entries a lane)
    int cn = 0;
    bool f[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int i = w * kIdxList + 16 * lane + j;
      f[j] = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
      cn += f[j];
    }
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    int e = x - cn;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      pre[w][16 * lane + j] = short(e);
      e += f[j];
    }
    if (lane == 31) pre[w][kIdxList] = short(x);
  }
  __syncthreads();
  for (int i = tid; i < nl * kIdxList; i += kNT) {
    const int li = i / kIdxList, j = i % kIdxList, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li][j];
    if (nl == 2) {
      const int m = li ^ 1;
      int lo = 0, hi = cnt[m];  // lower_bound of g in the other list
      const int* a = sg + m * kIdxList;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m][lo];
    }
    reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
  }
  for (int i = 4 * K + tid; i < kIdxLd; i += kNT) {
    const int tk = 4 * U + i - 4 * K;
    orow[i] = tk <= p ? tk : -1;
  }
  if (tid == 0) cntout[row] = 4 * K + (p + 1 - 4 * U);
}

}  // namespace p643
