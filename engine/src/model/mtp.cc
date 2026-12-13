// mtp.cc — the MTP drafter (contract and math: mtp.h; docs/model.md "MTP (layer 45) and the 5-draft chain").
//
// One draft() call = one stream-ordered program, captured as one CUDA graph per (B, step-0 rows, ndraft, selection
// bucket, head) (GraphCache: first sight eager, then captured, then replayed; the call's host inputs go up first as one
// pinned copy, StepInputs):
//   front  (M step-0 rows) embed (vocab half, 0 at position 0) → AR → eh_in (enorm ‖ hnorm) → eh_proj → input norm →
//          q_a ‖ kv_a → kv_a norm → latent store · wk, kpool gate → idx_kpool (pool keys + ring)
//   back   (B last rows)   q_a norm → q_b ‖ wq_b → [idx_weights → idx_query → idx_select → candidates AG] → idx_merge
//          (the shared list) → absorb → sparse MLA → v-up → o → AR → add + norm → shared expert ‖ routed W4A16 → AR →
//          add + norm (g) → head → logits AG → sample_rows (draft 1)
//   chain  (B rows, k = 1 … ndraft − 1) embed(d_k) → AR → eh_in (g) → eh_proj → input norm → q_a → q_a norm → q_b →
//          absorb → MLA on the shared list → v-up → o → AR → add + norm → MoE → AR → add + norm → head → AG → sample
// feed() runs the front alone (prefill kind), in passes of MtpCfg::feed_rows rows.
// Patches (patches.def, scheduling only — the same kernels on the same operands): P3000 mtp_pdl (kernels/dhead launched
// as programmatic dependents), P753 mtp_l2pf (window w of pfc: right before a collective the side stream pfs prefetches
// into L2 what the chain reads next — W0 logits gather → eh_proj, W1 u gather → q_a, W2 q gather → W_UV + o, W3 o AR →
// shared gate / up, W4 MoE AR → the head, W5 candidates gather → W_UK; joined at the forward's end), P3001 mtp_qs_side
// (each step's q rows into spec.qs on the side stream cps inside the graph instead of copies after it), P752
// mtp_graph_parts (the draft graph as two: the front, then the rest — the second's launch under the first's work).
// P684 spec_adapt (core/spec.h SpecRule): step 0 and each chain step as their own pieces (graphs), each piece's drafts
// and q probabilities read back, the next chain step run only while some sequence's stopping rule continues; each
// sequence keeps the drafts its rule reached (the same draws, counters and kernels as the whole chain: a kept draft is
// bitwise the base's). P809 spec_greedy: in those pieces a greedy sequence stops by the rule too instead of at
// rule.fixed — its drafts are the same argmax tokens, each with its probability at temperature 1 (kernels/sample
// greedy_conf_rows after the step's sample_rows) against rule.thg; only how many of them a round verifies changes.
#include "model/mtp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/log.h"
#include "core/stage.h"
#include "core/step.h"
#include "kernels/dhead/dhead.h"
#include "kernels/indexer/indexer.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "kernels/mla/mla.h"
#include "kernels/moe/moe.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

namespace glm53f {

namespace {

constexpr int kH = kMtpHidden;
constexpr int kQa = 1536, kKv = 512, kQkv = kQa + kKv;      // q_lora, kv_lora
constexpr int kHeads = 32;                                   // a rank (TP2)
constexpr int kQ = kHeads * 256;                             // q_b output a rank (32 heads × 256 NoPE)
constexpr int kIq = kIdxHeads * kIdxDim;                     // wq_b output (32 × 128)
constexpr int kShI = 1024;                                   // shared expert inter a rank
constexpr int kRingBytes = kIdxRing * 2 * kIdxDim * 2;       // the indexer ring a slot (kn, gate × 16 positions)
const std::string kP = "model.language_model.layers.45.";
// stage marks (core/stage.h: sync mode 1 names a failing stage, 2 times them by line; lines 6144 + this file's)
#define MTP_CHK(s, what) chk_stage(s, what, 6144 + __LINE__)

template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
uint16_t f2bf(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
float e4m3f(uint8_t b) { return e4m3_to_float(b); }
// MXFP8 [n, k] (e4m3, ue8m0 per 32) → bf16, exact (3 mantissa bits times a power of two)
std::vector<uint16_t> mx_to_bf16(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, long n, int k) {
  std::vector<uint16_t> o(size_t(n) * k);
  const int nt = std::max(1, std::min<int>(16, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (long r = t; r < n; r += nt)
        for (int j = 0; j < k; j++)
          o[size_t(r) * k + j] = f2bf(e4m3f(w[size_t(r) * k + j]) * ue8m0_to_float(s[size_t(r) * (k / 32) + j / 32]));
    });
  for (auto& x : th) x.join();
  return o;
}
template <typename T>
T* up(const std::vector<T>& v) {
  T* d = dmalloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
bf16* up_bf16(const Weights& W, const std::string& n, size_t len) {
  const auto& ti = W.info(n);
  auto b = W.slice(n);
  if (ti.dtype != "BF16" || b.size() != len * 2) qlog::fail("mtp", "%s: %s %zu B (bf16 %zu expected)", n.c_str(), ti.dtype.c_str(), b.size(), len);
  return reinterpret_cast<bf16*>(up(b));
}
// MXFP8 tensor → exact bf16 on the device ([n, k] this rank's slice)
bf16* up_mx_bf16(const Weights& W, const std::string& n, long rows, int k) {
  std::vector<int64_t> sh, ss;
  auto w = W.slice(n, &sh);
  auto s = W.slice(n + "_scale", &ss);
  if (W.info(n).dtype != "F8_E4M3" || sh.size() != 2 || sh[0] != rows || sh[1] != k || ss[1] * 32 != k)
    qlog::fail("mtp", "%s: not MXFP8 [%ld, %d]", n.c_str(), rows, k);
  return reinterpret_cast<bf16*>(up(mx_to_bf16(w, s, rows, k)));
}
GemmLin view(const GemmLin& L, int r0, int n) {  // rows r0 … r0 + n − 1 of an MXFP8 GemmLin (64-row aligned), same split
  if (L.fmt == kGemmFp8b || r0 % 64 || n % 64 || r0 + n > L.n) qlog::fail("mtp", "GemmLin view %d + %d of %d", r0, n, L.n);
  GemmLin v = L;
  const size_t T0 = size_t(r0) / 16, KB = size_t(L.k) / 32;
  v.n = n, v.npad = n, v.w = L.w + T0 * KB * 512, v.s = L.s + T0 * KB * 16;
  return v;
}

constexpr int kPfWin = 6, kPfCfg = kPfWin + 2;  // P753: windows, then delay (µs) and rate (GB/s)

// device inputs of a call (StepInputs block order)
enum { I_IDS, I_POS, I_RSLOT, I_HP, I_SEQA, I_SEQL, I_LROW, I_LSLOT, I_TEMP, I_TOPK, I_TOPP, I_MINP, I_SEED, I_CTR, I_N };

}  // namespace

struct Mtp::Impl {
  MtpCfg c;
  MtpShared sh;
  int V = 0, VH = 0, S = 0, ND = 0, FR = 0;

  // ---- weights (this rank) ----
  Lin eh, eh_h;                             // bf16 [4096, 8192] / this rank's 2048 output rows (+ P013 12-bit copy)
  bool ehs = true;
  bf16 *enorm = nullptr, *hnorm = nullptr, *in_norm = nullptr, *post_norm = nullptr, *sh_norm = nullptr;
  bf16 *qa_norm = nullptr, *kva_norm = nullptr;
  GemmLin qkva, qa_v, kva_v;                // q_a ‖ kv_a MXFP8 W8A8 [2048, 4096] and its two row views
  GemmLin qb, wqb, o, sh_gu, sh_dn;         // MXFP8 W8A8
  bf16* kvb = nullptr;                      // kv_b this rank [16384][512] bf16 (exact copy of the MXFP8 tensor)
  uint8_t *kvb8 = nullptr, *kvbs = nullptr; // … or as stored: e4m3 [16384][512], ue8m0 [16384][16]
  bool kv8 = true;
  Lin wk, kgate;                            // indexer wk (MXFP8 W8A16), kpool gate (bf16)
  bf16 *wp = nullptr, *kn_w = nullptr, *kn_b = nullptr, *ape = nullptr;
  IdxW iw;
  moe::MoeW* moe = nullptr;
  bf16* router = nullptr;
  float* rbias = nullptr;
  Lin lmq;                                  // draft head copy (NVFP4)
  int head = kMtpHeadTarget;
  size_t wbytes = 0;

  // ---- caches ----
  int k_lat = -1, k_idx = -1, k_ring = -1, w_idx = -1, w_mla = -1;
  MlaCache mc;
  IdxCache ic;
  uint8_t* idx_own = nullptr;               // fallback indexer pool (see bind)
  void *mla_ws = nullptr, *idx_ws = nullptr;
  size_t idx_wsb = 0;

  // ---- per slot ----
  struct Slot {
    long next = 0;     // first drafter position not written yet
    bool held = false; // its row next (hidden in pend) waits for its token
    uint32_t nonce = 0;
  };
  std::vector<Slot> sl;
  bf16* pend = nullptr;  // [S][4096]

  // ---- work ----
  bf16 *E, *X8, *U, *XN, *QKV, *KVN, *KR, *GT;                      // front rows [FR]
  bf16 *XL, *QA, *QC, *Q, *QI, *QLAT, *OLAT, *V8, *A, *R, *HM, *SH, *MO;  // back / chain rows [S]
  bf16 *QX, *PART;   // [S][64][512]: all heads' q_lat, then the peer's partials ([2][32][512] by rank) · this rank's
  float *LSE, *LX;   // partial of all 64 heads over its tokens · [S][64] its lse · the peer's lse (TP2, position split)
  bf16 *G, *UC;                                                     // [ND][S][4096]: g, u per step
  uint8_t *Q8, *SQ, *SQS;
  float *WTS, *WQ, *LH, *LF;
  IdxCand *CM, *C2;
  int *LIST, *CNT, *TOK, *IDS;
  bf16* UH;  // [FR][2048]: this rank's eh output columns (eh_split)
  int nd_run = 0;
  int* htok = nullptr;  // pinned [ND][S]
  float *PRB = nullptr, *hprb = nullptr;  // [ND][S] each draft's own q probability (sample_rows' prob): device, pinned
  int k_end = 0;        // forward(): chain steps 1 … k_end − 1 (the whole chain: nd_run; P684 pieces: 1)
  bool gconf = false;   // P809: this call's greedy rows get their argmax's probability in PRB (head_step; P684 pieces)
  int pf_end = 0;       // head_step k prefetches the next step's eh_proj (P753 window 0) while k + 1 < pf_end
  GemmWs ws;
  moe::MoeScratch* msc = nullptr;
  // P753 mtp_l2pf: paced L2 prefetches of the next weights on a side stream while the chain waits on a collective
  cudaStream_t pfs = nullptr;
  cudaEvent_t pf_fork = nullptr, pf_done = nullptr;
  bool pf_on = false, pf_out = false;
  // P3001 mtp_qs_side: the q rows into core/spec's qs inside the graph, each step's on a side stream
  cudaStream_t cps = nullptr;
  cudaEvent_t qs_fork = nullptr, qs_done = nullptr;
  float* qs_dst = nullptr;  // spec.qs this call (null: the rows are copied after the graph, as the base)
  int qnd = 0;              // a slot's q rows in spec.qs: the round loop's stride (Spec::ndraft() ≥ ND; a second, longer
                            // drafter beside this one sizes it — patch 3301)
  bool qs_out = false;
  double pfc[kPfCfg] = {12, 3, 9, 3, 3, 4, 2, 230};  // window MiB (W0 … W5), delay µs, GB/s — G53_MTP_L2PF overrides
  StepInputs in;
  GraphCache graphs;
  cudaEvent_t ev0, ev1;
  bool eager = false;
  double last_ms = 0;
  size_t wkb = 0;

  // per call (host)
  std::vector<int> h_ids, h_pos, h_rslot, h_lrow, h_lslot, h_topk;
  std::vector<const bf16*> h_hp;
  std::vector<IdxSeq> h_seqa, h_seql;
  std::vector<float> h_temp, h_topp, h_minp;
  std::vector<uint64_t> h_seed, h_ctr;

  template <typename T>
  T* at(int i) const { return reinterpret_cast<T*>(in.at(i)); }
  cudaStream_t st() const { return sh.s; }
  void ar(bf16* b, size_t n) { sh.comm->all_reduce(b, n, false, st(), false); }
  void send();
  void front(int M, int B, bool full, int kind);
  void back(int B, bool sel, int bucket);
  void chain_step(int k, int B);
  void head_step(int k, int B);
  void forward(int M, int B, bool sel, int bucket, int part = -1);
  void get_step(int k, int B);  // step k's drafts and q probabilities → htok / hprb row k (host), synchronized
  // P753: window w's prefetch of the ranges (in order, up to its budget) — forked from main here, joined at the end
  void pf(int w, const std::vector<L2Range>& r) {
    if (!pf_on || pfc[w] <= 0) return;
    CUDA_CHECK(cudaEventRecord(pf_fork, st()));
    CUDA_CHECK(cudaStreamWaitEvent(pfs, pf_fork, 0));
    size_t budget = size_t(pfc[w] * 1048576.0);
    for (size_t i = 0; i < r.size() && budget >= 16; i += kL2pfMax) {  // l2_prefetch takes ≤ kL2pfMax ranges a launch
      const int n = int(std::min<size_t>(kL2pfMax, r.size() - i));
      size_t b = 0;
      for (int j = 0; j < n; j++) b += r[i + j].bytes;
      l2_prefetch(r.data() + i, n, budget, i ? 0 : (long long)(pfc[kPfWin] * 1e3), pfc[kPfWin + 1], pfs);
      budget -= std::min(budget, b);
    }
    pf_out = true;
  }
  // kv_b's W_UK (vup: W_UV) rows of the 32 heads: rows 512h (+ 256) … + 255 of the e4m3 copy and their scales
  std::vector<L2Range> kvb_half(bool uv) const {
    std::vector<L2Range> r;
    for (int h = 0; h < kHeads; h++) {
      const size_t row = size_t(512) * h + (uv ? 256 : 0);
      if (kv8) r.push_back(L2Range{kvb8 + row * kMlaLat, size_t(256) * kMlaLat});
      else r.push_back(L2Range{kvb + row * kMlaLat, size_t(256) * kMlaLat * 2});
    }
    if (kv8) r.push_back(L2Range{kvbs, size_t(kHeads) * 512 * (kMlaLat / 32)});
    return r;
  }
  void pf_join() {
    if (pf_out) {
      CUDA_CHECK(cudaEventRecord(pf_done, pfs));
      CUDA_CHECK(cudaStreamWaitEvent(st(), pf_done, 0));
      pf_out = false;
    }
    if (qs_out) {
      CUDA_CHECK(cudaEventRecord(qs_done, cps));
      CUDA_CHECK(cudaStreamWaitEvent(st(), qs_done, 0));
      qs_out = false;
    }
  }
  static L2Range wr(const GemmLin& L) { return L2Range{L.w, size_t(L.npad) * L.k}; }
  static L2Range sr(const GemmLin& L) { return L2Range{L.s, size_t(L.npad) * L.k / 32}; }  // MXFP8 scales
  static L2Range lr(const Lin& L) {  // a bf16 Lin's decode weights: the P013 12-bit copy when it has one
    return L.pk ? L2Range{L.pk, size_t(L.npad / 16) * (L.k / 32) * 768} : L2Range{L.w, size_t(L.npad) * L.k * 2};
  }
  L2Range head_w() const {
    return head == kMtpHeadNvfp4 && lmq.w ? L2Range{lmq.w, size_t(lmq.npad) * lmq.k / 2} : wr(*sh.lm_head);
  }
  // u [M][4096] = eh_proj(X8): whole, or this rank's columns + the row gather (P753 window 1: next, the q_a weights)
  void eh_fwd(int M, bf16* u, const GemmLin& next) {
    if (!ehs) return lin_forward(eh, X8, u, M, st());
    lin_forward(eh_h, X8, UH, M, st());
    pf(1, {wr(next), sr(next)});  // the q_a (‖ kv_a) weights
    const AgPiece pc{UH, u, (long long)kH, (long long)kH * 2, 0, (long long)kH, kH};
    sh.comm->gather_rows(&pc, 1, M, st(), false);
  }
};

Mtp::Mtp(const MtpCfg& c, const MtpShared& sh) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  P.c = c, P.sh = sh;
  if (c.ndraft < 1 || c.ndraft > kMtpMaxDraft || c.max_rows < 1 || c.max_rows > kMtpMaxRows || c.slots < 1 ||
      (c.tp != 1 && c.tp != 2) || c.rank < 0 || c.rank >= c.tp || !sh.embed || !sh.lm_head || !sh.comm || !sh.s)
    qlog::fail("mtp", "config: ndraft %d (1…%d) · max_rows %d (1…%d) · slots %d · tp %d rank %d · shared pieces",
               c.ndraft, kMtpMaxDraft, c.max_rows, kMtpMaxRows, c.slots, c.tp, c.rank);
  P.V = sh.vocab, P.VH = sh.vocab_rows, P.S = c.slots, P.ND = c.ndraft;
  P.FR = std::max(c.max_rows, c.feed_rows);
  if (P.VH * c.tp != P.V || sh.lm_head->n != P.VH || sh.lm_head->k != kH || P.VH % 4)
    qlog::fail("mtp", "vocab %d · half %d · lm_head %d×%d", P.V, P.VH, sh.lm_head->n, sh.lm_head->k);
  P.head = c.head, P.kv8 = c.kvb_fp8, P.ehs = c.eh_split && c.tp == 2, P.nd_run = c.ndraft;
  P.sl.assign(P.S, Impl::Slot{});
  const size_t FR = P.FR, S = P.S, ND = P.ND;
  size_t b = 0;
  auto bf = [&](size_t n) { b += n * 2; return dmalloc<bf16>(n); };
  P.E = bf(FR * kH), P.X8 = bf(FR * 2 * kH), P.U = bf(FR * kH), P.XN = bf(FR * kH), P.QKV = bf(FR * kQkv);
  P.KVN = bf(FR * kKv), P.KR = bf(FR * kIdxDim), P.GT = bf(FR * kIdxDim);
  P.XL = bf(S * kH), P.QA = bf(S * kQa), P.QC = bf(S * kQa), P.Q = bf(S * kQ), P.QI = bf(S * kIq);
  P.QLAT = bf(S * kHeads * kMlaLat), P.OLAT = bf(S * kHeads * kMlaLat), P.V8 = bf(S * kQ), P.A = bf(S * kH);
  P.QX = bf(S * kMlaAllHeads * kMlaLat), P.PART = bf(S * kMlaAllHeads * kMlaLat);
  P.LSE = dmalloc<float>(S * kMlaAllHeads), P.LX = dmalloc<float>(S * kMlaAllHeads);
  b += S * kMlaAllHeads * 8;
  P.R = bf(S * kH), P.HM = bf(S * kH), P.SH = bf(S * kH), P.MO = bf(S * kH), P.G = bf(ND * S * kH), P.UC = bf(ND * S * kH);
  P.pend = bf(S * kH), P.UH = bf(FR * kH / 2);
  P.Q8 = dmalloc<uint8_t>(S * kIq), P.SQ = dmalloc<uint8_t>(S * kShI), P.SQS = dmalloc<uint8_t>(S * kShI);
  P.WTS = dmalloc<float>(S * kIdxHeads), P.WQ = dmalloc<float>(S * kIdxHeads);
  P.LH = dmalloc<float>(S * P.VH), P.LF = dmalloc<float>(ND * S * P.V);
  P.CM = dmalloc<IdxCand>(S * kIdxList), P.C2 = dmalloc<IdxCand>(2 * S * kIdxList);
  P.LIST = dmalloc<int>(S * kIdxLd), P.CNT = dmalloc<int>(S), P.TOK = dmalloc<int>(ND * S), P.IDS = dmalloc<int>(S * 8);
  b += S * (2 * kIq + 2 * kShI) + S * kIdxHeads * 8 + (S * P.VH + ND * S * P.V) * 4 + 3 * S * kIdxList * 8 +
       (S * kIdxLd + S + ND * S) * 4;
  CUDA_CHECK(cudaHostAlloc(&P.htok, ND * S * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&P.hprb, ND * S * sizeof(float), cudaHostAllocDefault));
  P.PRB = dmalloc<float>(ND * S);
  b += ND * S * 4;
  P.ws = gemm_ws_alloc(int(FR), 8192, kShI);
  b += FR * 8192 + FR * 256 + size_t(kGemmMaxDecRows) * kShI * 2;
  P.msc = moe::moe_scratch(64, sh.s);
  P.in.init({FR * 4, FR * 4, FR * 4, FR * 8, S * sizeof(IdxSeq), S * sizeof(IdxSeq), S * 4, S * 4, S * 4, S * 4, S * 4,
             S * 4, S * 8, ND * S * 8});
  CUDA_CHECK(cudaEventCreate(&P.ev0));
  CUDA_CHECK(cudaEventCreate(&P.ev1));
  CUDA_CHECK(cudaStreamCreateWithFlags(&P.pfs, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&P.cps, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&P.qs_fork, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&P.qs_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&P.pf_fork, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&P.pf_done, cudaEventDisableTiming));
  if (const char* e = std::getenv("G53_MTP_L2PF"); e && *e) parse_list(e, P.pfc, kPfCfg);
  P.wkb = b;
}

Mtp::~Mtp() {
  auto& P = *p_;
  cudaStreamSynchronize(P.sh.s);
  P.graphs.clear();
  for (void* x : {(void*)P.E, (void*)P.X8, (void*)P.U, (void*)P.XN, (void*)P.QKV, (void*)P.KVN, (void*)P.KR, (void*)P.GT,
                  (void*)P.XL, (void*)P.QA, (void*)P.QC, (void*)P.Q, (void*)P.QI, (void*)P.QLAT, (void*)P.OLAT,
                  (void*)P.QX, (void*)P.PART, (void*)P.LSE, (void*)P.LX,
                  (void*)P.V8, (void*)P.A, (void*)P.R, (void*)P.HM, (void*)P.SH, (void*)P.MO, (void*)P.G, (void*)P.UC,
                  (void*)P.pend, (void*)P.Q8, (void*)P.SQ, (void*)P.SQS, (void*)P.WTS, (void*)P.WQ, (void*)P.LH,
                  (void*)P.LF, (void*)P.CM, (void*)P.C2, (void*)P.LIST, (void*)P.CNT, (void*)P.TOK, (void*)P.PRB, (void*)P.IDS, (void*)P.UH, (void*)P.kvb, (void*)P.kvb8, (void*)P.kvbs,
                  (void*)P.enorm, (void*)P.hnorm, (void*)P.in_norm, (void*)P.post_norm, (void*)P.sh_norm,
                  (void*)P.qa_norm, (void*)P.kva_norm, (void*)P.wp, (void*)P.kn_w, (void*)P.kn_b, (void*)P.ape,
                  (void*)P.router, (void*)P.rbias, (void*)P.idx_own})
    if (x) cudaFree(x);
  if (P.htok) cudaFreeHost(P.htok);
  if (P.hprb) cudaFreeHost(P.hprb);
  lin_free(P.eh), lin_free(P.eh_h), lin_free(P.wk), lin_free(P.kgate), lin_free(P.lmq);
  for (GemmLin* L : {&P.qkva, &P.qb, &P.wqb, &P.o, &P.sh_gu, &P.sh_dn}) gemm_free(*L);
  gemm_ws_free(P.ws);
  if (P.moe) moe::moe_free(P.moe);
  if (P.msc) moe::moe_scratch_free(P.msc);
  P.in.destroy();
  cudaEventDestroy(P.ev0), cudaEventDestroy(P.ev1);
  cudaEventDestroy(P.pf_fork), cudaEventDestroy(P.pf_done), cudaEventDestroy(P.qs_fork), cudaEventDestroy(P.qs_done);
  if (P.pfs) cudaStreamDestroy(P.pfs);
  if (P.cps) cudaStreamDestroy(P.cps);
}

// ---- load ------------------------------------------------------------------------------------------------------------
void Mtp::declare(Caches& c) {
  auto& P = *p_;
  // latent rows fp8_ds_mla (528 B), split by position as the target's (a 256-token page on rank (t >> 8) & 1)
  P.k_lat = c.pos_kind("mtp.latent", kMlaRowFp8, 1, 1, 256, P.c.tp);
  P.k_idx = c.pos_kind("mtp.idx", size_t(kIdxKeyBytes) + 4, 1, kIdxPool, kIdxPagePools, P.c.tp);
  P.k_ring = c.state_kind("mtp.ring", kRingBytes, 1);
  P.w_idx = c.workspace("mtp.idx_ws", idx_ws_bytes(1, int(std::min<long>(P.c.max_pos, INT32_MAX)), P.c.tp, false), P.S);
  P.w_mla = c.workspace("mtp.mla_ws", mla_ws_bytes(), 1);
}

void Mtp::bind(const Caches& c) {
  auto& P = *p_;
  if (P.k_lat < 0) qlog::fail("mtp", "bind before declare");
  {  // this rank's latent rows: local token u = ((t >> 9) << 8) | (t & 255) at base + s·stride + u·528 (split 2)
    const long p0 = 256L * P.c.rank;
    uint8_t* l0 = c.row_at(P.k_lat, 0, 0, p0);
    P.mc = MlaCache{};
    P.mc.kv = l0, P.mc.split = P.c.tp, P.mc.rank = P.c.rank, P.mc.fp8 = true;
    if (P.S > 1) {
      const long long st = c.row_at(P.k_lat, 0, 1, p0) - l0;
      if (st % kMlaRowFp8) qlog::fail("mtp", "latent slot stride %lld", st);
      P.mc.slot_rows = long(st / kMlaRowFp8);
    } else {
      P.mc.slot_rows = long(P.c.max_pos / P.c.tp + 512);
    }
  }
  // the indexer pool: IdxCache addresses slot s's local page j at pool + (s·slot_pages + j)·kIdxPage — the paged kind
  // keeps each slot's local pages contiguous (core/cache) at a slot stride the pool rounds to 2 MiB chunks
  const int r = P.c.rank, tp = P.c.tp;
  const long p_own = long(kIdxPagePools) * kIdxPool * r;  // the first position of this rank's first page
  uint8_t* b0 = c.row_at(P.k_idx, 0, 0, p_own);
  const long long stride = P.S > 1 ? (long long)(c.row_at(P.k_idx, 0, 1, p_own) - b0) : 0;
  const long pages = ((P.c.max_pos + kIdxPool - 1) / kIdxPool + kIdxPagePools - 1) / kIdxPagePools;
  const long local = (pages + tp - 1) / tp;
  if (b0 && (P.S == 1 || (stride > 0 && stride % kIdxPage == 0))) {
    P.ic.pool = b0, P.ic.slot_pages = P.S > 1 ? long(stride / kIdxPage) : local;
  } else {  // a slot stride that is not a whole number of pages (the pooled kinds' 2 MiB chunks): own memory
    qlog::warn("mtp", "indexer pool: slot stride %lld B is not a multiple of %d (IdxCache has no byte stride) — "
               "private %.1f MiB (outside the KV pool, no checkpoint of its open page)", stride, kIdxPage,
               double(local) * kIdxPage * P.S / 1048576.0);
    P.idx_own = dmalloc<uint8_t>(size_t(local) * kIdxPage * P.S);
    P.ic.pool = P.idx_own, P.ic.slot_pages = local;
  }
  const StateView rv = c.state(P.k_ring, 0);
  if (rv.pages != 1 || rv.stride != kRingBytes) qlog::fail("mtp", "ring state %lld B × %d pages", rv.stride, rv.pages);
  P.ic.ring = reinterpret_cast<bf16*>(rv.base), P.ic.rank = r, P.ic.nrank = tp;
  P.mla_ws = c.ws(P.w_mla), P.idx_ws = c.ws(P.w_idx);
  P.idx_wsb = idx_ws_bytes(1, int(std::min<long>(P.c.max_pos, INT32_MAX)), tp, false) * P.S;
}

void Mtp::upload(const Weights& W) {
  auto& P = *p_;
  const std::string a = kP + "self_attn.", m = kP + "mlp.";
  const int pack = patch::on(patch::lin_pack12) ? (patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both)
                                                : kPack12None;
  size_t b = 0;
  {
    std::vector<int64_t> sh;
    auto w = W.slice(kP + "eh_proj.weight", &sh);  // replicated: the whole [4096, 8192]
    if (W.info(kP + "eh_proj.weight").dtype != "BF16" || sh.size() != 2 || sh[0] != kH || sh[1] != 2 * kH)
      qlog::fail("mtp", "eh_proj: not bf16 [4096, 8192]");
    const double pb = pack == kPack12Only ? 1.5 : pack == kPack12Both ? 3.5 : 2.0;  // bytes a weight kept
    if (!P.ehs || P.c.t_all) P.eh = lin_make(WMat::BF16, kH, 2 * kH, w.data(), nullptr, 0, pack), b += size_t(pb * kH * 2 * kH);
    if ((P.ehs || P.c.t_all) && P.c.tp == 2) {
      const size_t half = size_t(kH / 2) * 2 * kH * 2;  // this rank's 2048 output rows
      P.eh_h = lin_make(WMat::BF16, kH / 2, 2 * kH, w.data() + P.c.rank * half, nullptr, 0, pack);
      b += size_t(pb * kH / 2 * 2 * kH);
    }
  }
  P.enorm = up_bf16(W, kP + "enorm.weight", kH), P.hnorm = up_bf16(W, kP + "hnorm.weight", kH);
  P.in_norm = up_bf16(W, kP + "input_layernorm.weight", kH);
  P.post_norm = up_bf16(W, kP + "post_attention_layernorm.weight", kH);
  P.sh_norm = up_bf16(W, kP + "shared_head.norm.weight", kH);
  P.qa_norm = up_bf16(W, a + "q_a_layernorm.weight", kQa), P.kva_norm = up_bf16(W, a + "kv_a_layernorm.weight", kKv);
  P.qkva = gemm_upload(W, {a + "q_a_proj.weight", a + "kv_a_proj_with_mqa.weight"});
  P.qb = gemm_upload(W, {a + "q_b_proj.weight"});
  P.wqb = gemm_upload(W, {a + "indexer.wq_b.weight"});
  P.o = gemm_upload(W, {a + "o_proj.weight"});
  P.sh_gu = gemm_upload(W, {m + "shared_experts.gate_proj.weight", m + "shared_experts.up_proj.weight"}, 1);
  P.sh_dn = gemm_upload(W, {m + "shared_experts.down_proj.weight"});
  for (const GemmLin* L : {&P.qkva, &P.qb, &P.wqb, &P.o, &P.sh_gu, &P.sh_dn})
    if (L->fmt != kGemmMxfp8A8) qlog::fail("mtp", "layer 45 projection not MXFP8 (format %d)", L->fmt);
  if (P.qkva.n != kQkv || P.qkva.k != kH || P.qb.n != kQ || P.qb.k != kQa || P.wqb.n != kIq || P.wqb.k != kQa ||
      P.o.n != kH || P.o.k != kQ || P.sh_gu.n != 2 * kShI || P.sh_dn.k != kShI)
    qlog::fail("mtp", "projection shapes: q_a‖kv_a %d×%d · q_b %d×%d · wq_b %d · o %d×%d · shared %d / %d", P.qkva.n,
               P.qkva.k, P.qb.n, P.qb.k, P.wqb.n, P.o.n, P.o.k, P.sh_gu.n, P.sh_dn.k);
  P.qa_v = view(P.qkva, 0, kQa), P.kva_v = view(P.qkva, kQa, kKv);
  for (const GemmLin* L : {&P.qkva, &P.qb, &P.wqb, &P.o, &P.sh_gu, &P.sh_dn}) b += size_t(L->npad) * L->k * 33 / 32;
  if (!P.c.kvb_fp8 || P.c.t_all) {
    P.kvb = up_mx_bf16(W, a + "kv_b_proj.weight", kHeads * 512, kMlaLat);
    b += size_t(kHeads) * 512 * kMlaLat * 2;
  }
  if (P.c.kvb_fp8 || P.c.t_all) {
    std::vector<int64_t> s1, s2;
    auto w8 = W.slice(a + "kv_b_proj.weight", &s1);
    auto s8 = W.slice(a + "kv_b_proj.weight_scale", &s2);
    if (s1.size() != 2 || s1[0] != kHeads * 512 || s1[1] != kMlaLat || s2.size() != 2 || s2[1] != kMlaLat / 32)
      qlog::fail("mtp", "kv_b_proj: not MXFP8 [%d, %d] this rank", kHeads * 512, kMlaLat);
    P.kvb8 = up(w8), P.kvbs = up(s8);
    b += w8.size() + s8.size();
  }
  P.wk = lin_upload(W, {a + "indexer.wk.weight"});
  P.kgate = lin_upload(W, {a + "indexer.index_kpool_compress_gate"});
  if (P.wk.n != kIdxDim || P.wk.k != kH || P.kgate.n != kIdxDim || P.kgate.k != kH) qlog::fail("mtp", "indexer wk / gate");
  P.wp = up_mx_bf16(W, a + "indexer.weights_proj.weight", kIdxHeads, kH);
  P.kn_w = up_bf16(W, a + "indexer.k_norm.weight", kIdxDim), P.kn_b = up_bf16(W, a + "indexer.k_norm.bias", kIdxDim);
  P.ape = up_bf16(W, a + "indexer.index_kpool_compress_ape", kIdxPool * kIdxDim);
  P.iw = IdxW{P.wp, P.kn_w, P.kn_b, P.ape};
  b += size_t(kIdxDim) * kH * 3 + size_t(kIdxHeads) * kH * 2;
  // routed experts W4A16 (plain e4m3 scales), router
  P.moe = moe::moe_alloc(moe::kW4A16);
  b += moe::kE * moe::kExpertBytes + moe::kRouterBytes;
  {
    constexpr size_t kGU = size_t(moe::kI) * moe::kH / 2, kGUs = size_t(moe::kI) * moe::kH / 16;
    constexpr size_t kD = size_t(moe::kH) * moe::kI / 2, kDs = size_t(moe::kH) * moe::kI / 16;
    constexpr size_t kOne = 2 * kGU + 2 * kGUs + kD + kDs;
    constexpr int kBatch = 32;
    std::vector<uint8_t> hb(kOne * kBatch);
    uint8_t* d = dmalloc<uint8_t>(kOne * kBatch);
    for (int e0 = 0; e0 < moe::kE; e0 += kBatch) {
      const int ne = std::min(kBatch, moe::kE - e0);
      std::vector<Weights::Job> jobs;
      std::vector<float> g(size_t(ne) * 3);
      for (int i = 0; i < ne; i++) {
        const std::string x = m + "experts." + std::to_string(e0 + i) + ".";
        uint8_t* q = hb.data() + kOne * i;
        const std::pair<const char*, size_t> parts[6] = {{"gate_proj.weight", kGU}, {"gate_proj.weight_scale", kGUs},
                                                         {"up_proj.weight", kGU},   {"up_proj.weight_scale", kGUs},
                                                         {"down_proj.weight", kD},  {"down_proj.weight_scale", kDs}};
        for (const auto& [n, len] : parts) {
          if (W.local_bytes(x + n) != len) qlog::fail("mtp", "%s%s: %llu B (expected %zu)", x.c_str(), n,
                                                       (unsigned long long)W.local_bytes(x + n), len);
          jobs.push_back({x + n, q});
          q += len;
        }
        for (int j = 0; j < 3; j++) {
          const char* n = j == 0 ? "gate_proj.weight_scale_2" : j == 1 ? "up_proj.weight_scale_2" : "down_proj.weight_scale_2";
          auto v = W.slice(x + n);
          if (v.size() != 4) qlog::fail("mtp", "%s%s: %zu B", x.c_str(), n, v.size());
          std::memcpy(&g[size_t(i) * 3 + j], v.data(), 4);
        }
      }
      W.read_many(jobs);
      CUDA_CHECK(cudaMemcpy(d, hb.data(), kOne * ne, cudaMemcpyHostToDevice));
      for (int i = 0; i < ne; i++) {
        const uint8_t* q = d + kOne * i;
        moe::ExpertSrc es{q, q + kGU, q + kGU + kGUs, q + 2 * kGU + kGUs, q + 2 * kGU + 2 * kGUs,
                          q + 2 * kGU + 2 * kGUs + kD, moe::kH / 2, moe::kH / 16, moe::kH / 2, moe::kH / 16,
                          moe::kI / 2, moe::kI / 16, g[size_t(i) * 3], g[size_t(i) * 3 + 1], g[size_t(i) * 3 + 2]};
        moe::moe_pack_expert(P.moe, e0 + i, es, P.sh.s);
      }
      CUDA_CHECK(cudaStreamSynchronize(P.sh.s));
    }
    cudaFree(d);
  }
  P.router = up_bf16(W, m + "gate.weight", size_t(moe::kE) * kH);
  {
    auto v = W.slice(m + "gate.e_score_correction_bias");
    if (v.size() != size_t(moe::kE) * 4) qlog::fail("mtp", "router bias %zu B", v.size());
    P.rbias = reinterpret_cast<float*>(up(v));
  }
  moe::moe_set_router(P.moe, P.router, P.rbias, P.sh.s);
  // the draft head copy: this rank's lm_head half, exact bf16 (MXFP8 dequant), then NVFP4 (draft only)
  if (P.c.head == kMtpHeadNvfp4 || P.c.t_all) {
    std::vector<int64_t> s1, s2;
    auto w = W.slice("lm_head.weight", &s1);
    auto s = W.slice("lm_head.weight_scale", &s2);
    if (s1.size() != 2 || s1[0] != P.VH || s1[1] != kH) qlog::fail("mtp", "lm_head slice");
    const auto hb = mx_to_bf16(w, s, P.VH, kH);
    P.lmq = lin_make_nvfp4(P.VH, kH, reinterpret_cast<const bf16*>(hb.data()));
    b += size_t(P.VH) * kH / 2 + size_t(P.VH) * kH / 16;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes = b;
}

size_t Mtp::weight_bytes() const { return p_->wbytes; }
size_t Mtp::work_bytes() const { return p_->wkb; }

// ---- the program -------------------------------------------------------------------------------------------------
void Mtp::Impl::send() {
  const size_t FRn = h_ids.size(), Sn = h_lrow.size();
  StepInputs::Up u[I_N] = {
      {at<int>(I_IDS), h_ids.data(), FRn * 4},          {at<int>(I_POS), h_pos.data(), FRn * 4},
      {at<int>(I_RSLOT), h_rslot.data(), FRn * 4},      {at<void*>(I_HP), h_hp.data(), FRn * 8},
      {at<IdxSeq>(I_SEQA), h_seqa.data(), h_seqa.size() * sizeof(IdxSeq)},
      {at<IdxSeq>(I_SEQL), h_seql.data(), h_seql.size() * sizeof(IdxSeq)},
      {at<int>(I_LROW), h_lrow.data(), Sn * 4},         {at<int>(I_LSLOT), h_lslot.data(), Sn * 4},
      {at<float>(I_TEMP), h_temp.data(), h_temp.size() * 4}, {at<int>(I_TOPK), h_topk.data(), h_topk.size() * 4},
      {at<float>(I_TOPP), h_topp.data(), h_topp.size() * 4}, {at<float>(I_MINP), h_minp.data(), h_minp.size() * 4},
      {at<uint64_t>(I_SEED), h_seed.data(), h_seed.size() * 8}, {at<uint64_t>(I_CTR), h_ctr.data(), h_ctr.size() * 8}};
  const size_t end = size_t(in.at(I_CTR) - in.base()) + size_t(ND) * S * 8;
  in.send_pinned(u, I_N, end, st());
}

// rows [0, M) of the step-0 rows (B sequences in h_seqa): caches; full: q_a too (the back reads it)
void Mtp::Impl::front(int M, int B, bool full, int kind) {
  cudaStream_t s = st();
  dhead::embed(sh.embed, sh.vocab_off, sh.vocab_rows, at<int>(I_IDS), at<int>(I_POS), M, E, s);
  MTP_CHK(s, "mtp.embed");
  pf(0, {lr(ehs ? eh_h : eh)});  // P753 window 0: the eh_proj weights
  ar(E, size_t(M) * kH);
  MTP_CHK(s, "mtp.embed_ar");
  dhead::eh_in(E, at<const bf16*>(I_HP), nullptr, 0, enorm, hnorm, M, X8, s);
  eh_fwd(M, U, full ? qkva : kva_v);
  MTP_CHK(s, "mtp.eh");
  dhead::rmsnorm(U, kH, nullptr, in_norm, kH, M, XN, kH, s);
  if (full) {
    gemm(kind, GemmOut{&qkva, QKV, kQkv}, GemmAct{XN, kH}, M, ws, s);
  } else {
    gemm(kind, GemmOut{&kva_v, QKV + kQa, kQkv}, GemmAct{XN, kH}, M, ws, s);
  }
  dhead::rmsnorm(QKV + kQa, kQkv, nullptr, kva_norm, kKv, M, KVN, kKv, s);
  mla_kv_store(KVN, kKv, at<int>(I_RSLOT), at<int>(I_POS), M, mc, s);
  MTP_CHK(s, "mtp.qkv_a+store");
  lin_forward(wk, XN, KR, M, s);
  lin_forward(kgate, XN, GT, M, s);
  idx_kpool(KR, GT, at<IdxSeq>(I_SEQA), B, M, iw, ic, s);
  MTP_CHK(s, "mtp.kpool");
}

void Mtp::Impl::head_step(int k, int B) {
  cudaStream_t s = st();
  const bf16* g = G + size_t(k) * S * kH;
  if (head == kMtpHeadNvfp4 && lmq.w) lin_forward_f32(lmq, g, LH, B, s);
  else gemm(kGemmDec, GemmOut{sh.lm_head, LH, VH, kEpiF32}, GemmAct{g, kH}, B, ws, s);
  MTP_CHK(s, "mtp.head");
  float* lf = LF + size_t(k) * S * V;
  if (k + 1 < pf_end) pf(0, {lr(ehs ? eh_h : eh)});  // P753 window 0 (logits gather, sampling, embedding): the next eh_proj
  const AgPiece pc{LH, lf, (long long)VH * 4, (long long)V * 4, 0, (long long)VH * 4, VH * 4};
  sh.comm->gather_rows(&pc, 1, B, s, false);
  MTP_CHK(s, "mtp.logits_ag");
  sample_rows(lf, B, V, at<float>(I_TEMP), at<int>(I_TOPK), at<float>(I_TOPP), at<float>(I_MINP), at<uint64_t>(I_SEED),
              at<uint64_t>(I_CTR) + size_t(k) * S, TOK + size_t(k) * S, PRB + size_t(k) * S, s);
  MTP_CHK(s, "mtp.sample");
  if (gconf) {  // P809: a greedy row's q probability = its argmax's probability (the stopping rule's input)
    greedy_conf_rows(lf, B, V, at<float>(I_TEMP), TOK + size_t(k) * S, PRB + size_t(k) * S, s);
    MTP_CHK(s, "mtp.gconf");
  }
  if (qs_dst) {  // P3001: this step's q rows under the next step
    CUDA_CHECK(cudaEventRecord(qs_fork, s));
    CUDA_CHECK(cudaStreamWaitEvent(cps, qs_fork, 0));
    dhead::qs_rows(lf, B, V, at<int>(I_LSLOT), at<float>(I_TEMP), qs_dst, long(qnd) * V, k, cps);
    qs_out = true;
  }
}

// the layer after q (Q [B][8192]) and the step's u rows (ur: row index array into u, or null): attention on the shared
// list, o, MoE, g = G[k]
static void layer_rest(Mtp::Impl& P, int k, int B, const bf16* u, const int* ur);

void Mtp::Impl::back(int B, bool sel, int bucket) {
  cudaStream_t s = st();
  const int* lrow = at<int>(I_LROW);
  const bool glue = patch::on(patch::mtp_pdl);  // P3000: the row gathers folded into their readers
  if (glue) {
    dhead::rmsnorm_cp(QKV, kQkv, lrow, qa_norm, kQa, B, QC, kQa, XN, XL, s);
  } else {
    gather_rows(XN, long(kH) * 2, lrow, B, XL, long(kH) * 2, kH * 2, s);
    dhead::rmsnorm(QKV, kQkv, lrow, qa_norm, kQa, B, QC, kQa, s);
  }
  const GemmOut qo[2] = {GemmOut{&qb, Q, kQ}, GemmOut{&wqb, QI, kIq}};
  gemm(kGemmDec, qo, sel ? 2 : 1, GemmAct{QC, kQa}, B, ws, s);
  MTP_CHK(s, "mtp.q_b");
  const IdxSeq* sq = at<IdxSeq>(I_SEQL);
  if (sel) {
    idx_weights(XL, B, iw, WTS, s);
    idx_query(QI, WTS, B, Q8, WQ, s);
    idx_select(Q8, WQ, sq, B, B, bucket, false, ic, CM, idx_ws, idx_wsb, s);
    if (c.tp > 1) {
      pf(5, kvb_half(false));  // P753 window 5: absorb's W_UK
      const AgPiece pc{CM, C2, (long long)kIdxList * 8, (long long)kIdxList * 8, 0, (long long)B * kIdxList * 8,
                       kIdxList * 8};
      sh.comm->gather_rows(&pc, 1, B, s, false);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(C2, CM, size_t(B) * kIdxList * 8, cudaMemcpyDeviceToDevice, s));
    }
  }
  idx_merge(C2, c.tp, sq, B, B, LIST, CNT, s);
  MTP_CHK(s, "mtp.select");
  if (glue) {
    layer_rest(*this, 0, B, U, lrow);  // step 0's u of the last rows read in place
  } else {
    gather_rows(U, long(kH) * 2, lrow, B, UC, long(kH) * 2, kH * 2, s);  // step 0's u of the last rows
    layer_rest(*this, 0, B, UC, nullptr);
  }
}

static void layer_rest(Mtp::Impl& P, int k, int B, const bf16* u, const int* ur) {
  cudaStream_t s = P.st();
  if (P.kv8) dhead::absorb8(P.Q, kQ, P.kvb8, P.kvbs, B, P.QLAT, s);
  else mla_absorb(P.Q, kQ, P.kvb, kMlaHeads, B, P.QLAT, kMlaDec, s);
  MTP_CHK(s, "mtp.absorb");
  if (P.c.tp == 2) {  // position split (as the target): all 64 heads over this rank's tokens, the exchange, the merge
    const long h = long(kHeads) * kMlaLat * 2;
    const AgPiece q{P.QLAT, P.QX, h, 2 * h, 0, h, int(h)};
    {  // P753 window 2 (q gather, attention, partial exchange, merge): v-up's W_UV, then o
      auto r = P.kvb_half(true);
      r.push_back(Mtp::Impl::wr(P.o)), r.push_back(Mtp::Impl::sr(P.o));
      P.pf(2, r);
    }
    P.sh.comm->gather_rows(&q, 1, B, s, false);
    MTP_CHK(s, "mtp.q_ag");
    MlaOut out;
    out.part = P.PART, out.part_bf16 = true, out.lse = P.LSE;
    mla_attn(P.QX, kMlaAllHeads, P.LIST, kIdxLd, P.CNT, P.at<int>(I_LSLOT), B, P.mc, out, P.mla_ws, kMlaDec, s);
    MTP_CHK(s, "mtp.attn");
    const int r = P.c.rank, pr = 1 - r;
    const AgPiece x[2] = {AgPiece{P.PART + size_t(pr) * kHeads * kMlaLat, P.QX, 2 * h, 2 * h, 0, h, int(h)},
                          AgPiece{P.LSE + pr * kHeads, P.LX, kMlaAllHeads * 4, kMlaAllHeads * 4, 0, kHeads * 4,
                                  kHeads * 4}};
    P.sh.comm->gather_rows(x, 2, B, s, false);
    MTP_CHK(s, "mtp.part_ag");
    const bf16* own = P.PART + size_t(r) * kHeads * kMlaLat;
    const bf16* peer = P.QX + size_t(pr) * kHeads * kMlaLat;
    const float *lo = P.LSE + r * kHeads, *lp = P.LX + pr * kHeads;
    mla_merge(r ? peer : own, r ? lp : lo, r ? own : peer, r ? lo : lp, long(kMlaAllHeads) * kMlaLat, kMlaAllHeads,
              true, B, P.OLAT, nullptr, s);
    MTP_CHK(s, "mtp.merge");
  } else {
    MlaOut out;
    out.o = P.OLAT;
    mla_attn(P.QLAT, kMlaHeads, P.LIST, kIdxLd, P.CNT, P.at<int>(I_LSLOT), B, P.mc, out, P.mla_ws, kMlaDec, s);
    MTP_CHK(s, "mtp.attn");
  }
  if (P.kv8) dhead::vup8(P.OLAT, P.kvb8, P.kvbs, B, P.V8, kQ, s);
  else mla_vup(P.OLAT, P.kvb, B, P.V8, kQ, kMlaDec, s);
  MTP_CHK(s, "mtp.vup");
  gemm(kGemmDec, GemmOut{&P.o, P.A, kH}, GemmAct{P.V8, kQ}, B, P.ws, s);
  MTP_CHK(s, "mtp.o");
  P.pf(3, {Mtp::Impl::wr(P.sh_gu), Mtp::Impl::sr(P.sh_gu)});  // P753 window 3: the shared expert's gate / up
  P.ar(P.A, size_t(B) * kH);
  MTP_CHK(s, "mtp.o_ar");
  dhead::add_rmsnorm(P.A, u, ur, P.post_norm, B, P.R, P.HM, s);
  GemmOut gu{&P.sh_gu, nullptr, 0, kEpiGluQ};
  gu.q = P.SQ, gu.qs = P.SQS, gu.ldq = kShI;
  gemm(kGemmDec, gu, GemmAct{P.HM, kH}, B, P.ws, s);
  GemmAct da;
  da.q = P.SQ, da.qs = P.SQS, da.ldq = kShI;
  gemm(kGemmDec, GemmOut{&P.sh_dn, P.SH, kH}, da, B, P.ws, s);
  MTP_CHK(s, "mtp.shared");
  moe::moe_forward(P.moe, P.msc, moe::kDec, P.HM, kH, B, P.MO, kH, P.SH, P.IDS, nullptr, s);
  MTP_CHK(s, "mtp.moe");
  P.pf(4, {P.head_w()});  // P753 window 4: the head's first rows
  P.ar(P.MO, size_t(B) * kH);
  MTP_CHK(s, "mtp.moe_ar");
  dhead::add_rmsnorm(P.MO, P.R, nullptr, P.sh_norm, B, nullptr, P.G + size_t(k) * P.S * kH, s);
  P.head_step(k, B);
}

void Mtp::Impl::chain_step(int k, int B) {
  cudaStream_t s = st();
  dhead::embed(sh.embed, sh.vocab_off, sh.vocab_rows, TOK + size_t(k - 1) * S, nullptr, B, E, s);
  MTP_CHK(s, "mtp.c_embed");
  ar(E, size_t(B) * kH);
  MTP_CHK(s, "mtp.c_embed_ar");
  bf16* u = UC + size_t(k) * S * kH;
  dhead::eh_in(E, nullptr, G + size_t(k - 1) * S * kH, kH, enorm, hnorm, B, X8, s);
  eh_fwd(B, u, qa_v);
  MTP_CHK(s, "mtp.c_eh");
  dhead::rmsnorm(u, kH, nullptr, in_norm, kH, B, XL, kH, s);
  gemm(kGemmDec, GemmOut{&qa_v, QA, kQa}, GemmAct{XL, kH}, B, ws, s);
  dhead::rmsnorm(QA, kQa, nullptr, qa_norm, kQa, B, QC, kQa, s);
  gemm(kGemmDec, GemmOut{&qb, Q, kQ}, GemmAct{QC, kQa}, B, ws, s);
  MTP_CHK(s, "mtp.c_q");
  layer_rest(*this, k, B, u, nullptr);
}

// part 0 / 1 of the draft program (P752: two graphs; part −1: the whole). The side streams join at a part's end only
// (a join followed by a programmatic launch inside one graph would give that kernel two programmatic in-edges).
void Mtp::Impl::forward(int M, int B, bool sel, int bucket, int part) {
  if (part <= 0) front(M, B, true, kGemmDec);
  if (part == 0) return pf_join();
  back(B, sel, bucket);
  for (int k = 1; k < k_end; k++) chain_step(k, B);
  pf_join();
}

void Mtp::Impl::get_step(int k, int B) {
  cudaStream_t s = st();
  CUDA_CHECK(cudaMemcpyAsync(htok + size_t(k) * S, TOK + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hprb + size_t(k) * S, PRB + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// ---- calls ---------------------------------------------------------------------------------------------------------
void Mtp::feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  // the rows to write now (a held last row: its hidden kept for the first draft)
  struct Seg { int slot, pos0, n; const bf16* h0; const int* next; };
  std::vector<Seg> segs;
  for (const auto& r : rows) {
    if (r.slot < 0 || r.slot >= P.S || r.n < 0 || r.pos0 < 0 || int(r.next.size()) != r.n || r.pos0 + r.n > P.c.max_pos)
      qlog::fail("mtp", "feed: slot %d · positions %d + %d · %zu next tokens", r.slot, r.pos0, r.n, r.next.size());
    if (!r.n) continue;
    auto& q = P.sl[r.slot];
    int n = r.n;
    if (r.next[n - 1] < 0) {  // the prompt's last row: held
      CUDA_CHECK(cudaMemcpyAsync(P.pend + size_t(r.slot) * kH, h + size_t(r.row + n - 1) * ldh, kH * 2,
                                 cudaMemcpyDeviceToDevice, s));
      n--;
      q.held = true;
    } else {
      q.held = false;
    }
    for (int i = 0; i < n; i++)
      if (r.next[i] < 0) qlog::fail("mtp", "feed: slot %d row %d has no next token", r.slot, i);
    if (r.pos0 > q.next) qlog::warn("mtp", "feed: slot %d rows from %d, drafter rows end at %ld (gap)", r.slot, r.pos0, q.next);
    q.next = r.pos0 + n;
    if (n) segs.push_back({r.slot, r.pos0, n, h + size_t(r.row) * ldh, r.next.data()});
  }
  // passes of ≤ FR rows (a sequence may continue in the next pass: its ring carries the open pool)
  size_t si = 0;
  int off = 0;
  while (si < segs.size()) {
    P.h_ids.clear(), P.h_pos.clear(), P.h_rslot.clear(), P.h_hp.clear(), P.h_seqa.clear();
    P.h_lrow.clear(), P.h_lslot.clear(), P.h_temp.clear(), P.h_topk.clear(), P.h_topp.clear(), P.h_minp.clear();
    P.h_seed.clear(), P.h_ctr.clear();
    int M = 0;
    while (si < segs.size() && M < P.FR) {
      const Seg& g = segs[si];
      const int n = std::min(g.n - off, P.FR - M);
      P.h_seqa.push_back(IdxSeq{g.slot, g.pos0 + off, M, n});
      for (int i = 0; i < n; i++) {
        P.h_ids.push_back(g.next[off + i]), P.h_pos.push_back(g.pos0 + off + i), P.h_rslot.push_back(g.slot);
        P.h_hp.push_back(g.h0 + size_t(off + i) * ldh);
      }
      M += n, off += n;
      if (off == g.n) si++, off = 0;
    }
    if (int(P.h_seqa.size()) > P.S) qlog::fail("mtp", "feed: %zu sequences in a pass > %d slots", P.h_seqa.size(), P.S);
    P.send();
    P.pf_on = false;
    P.front(M, int(P.h_seqa.size()), false, prefill ? kGemmPrefill : kGemmDec);
  }
}

void Mtp::draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows,
                Spec& spec, int kov) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  if (seqs.size() != rows.size()) qlog::fail("mtp", "draft: %zu sequences, %zu row sets", seqs.size(), rows.size());
  P.h_ids.clear(), P.h_pos.clear(), P.h_rslot.clear(), P.h_hp.clear(), P.h_seqa.clear(), P.h_seql.clear();
  P.h_lrow.clear(), P.h_lslot.clear(), P.h_temp.clear(), P.h_topk.clear(), P.h_topp.clear(), P.h_minp.clear();
  P.h_seed.clear(), P.h_ctr.assign(size_t(P.ND) * P.S, 0);
  std::vector<SpecSeq*> on;  // the sequences that draft (a source row exists)
  int maxp = 0;
  bool sel = false, held = false;  // held: some sequence drafts from its held prompt row (its first drafts)
  for (size_t b = 0; b < seqs.size(); b++) {
    SpecSeq& q = *seqs[b];
    const MtpRows& r = rows[b];
    q.drafts.clear(), q.conf.clear(), q.qp.clear();
    if (q.slot < 0 || q.slot >= P.S || r.slot != q.slot) qlog::fail("mtp", "draft: slot %d / rows of slot %d", q.slot, r.slot);
    auto& z = P.sl[q.slot];
    const int M0 = int(P.h_ids.size());
    if (r.n == 0) {
      if (!z.held || z.next != q.pos - 1) {
        spec.qd[q.slot].prob = false;
        continue;  // no source row: no drafts this round
      }
      P.h_ids.push_back(q.last), P.h_pos.push_back(q.pos - 1), P.h_rslot.push_back(q.slot);
      P.h_hp.push_back(P.pend + size_t(q.slot) * kH);
      held = true;
      z.nonce = 0;  // a request's first drafts: its draft randomness counts from here, whatever the slot did before
                    // (a restored prompt = the same prompt read cold, for a seed)
    } else {
      if (r.pos0 + r.n != q.pos || int(r.next.size()) != r.n - 1 || r.pos0 < 0)
        qlog::fail("mtp", "draft: slot %d rows %d + %d end ≠ q.pos − 1 = %d (or %zu next tokens)", q.slot, r.pos0, r.n,
                   q.pos - 1, r.next.size());
      if (r.pos0 > z.next) qlog::warn("mtp", "draft: slot %d rows from %d, drafter rows end at %ld (gap)", q.slot, r.pos0, z.next);
      for (int i = 0; i < r.n; i++) {
        P.h_ids.push_back(i + 1 < r.n ? r.next[i] : q.last), P.h_pos.push_back(r.pos0 + i), P.h_rslot.push_back(q.slot);
        P.h_hp.push_back(h + size_t(r.row + i) * ldh);
      }
    }
    z.held = false, z.next = q.pos;
    const int n = int(P.h_ids.size()) - M0, bi = int(on.size());
    P.h_seqa.push_back(IdxSeq{q.slot, q.pos - n, M0, n});
    P.h_seql.push_back(IdxSeq{q.slot, q.pos - 1, bi, 1});
    P.h_lrow.push_back(M0 + n - 1), P.h_lslot.push_back(q.slot);
    P.h_temp.push_back(q.temp), P.h_topk.push_back(q.top_k), P.h_topp.push_back(q.top_p), P.h_minp.push_back(q.min_p);
    P.h_seed.push_back(q.seed);
    const uint64_t nonce = ++z.nonce;
    for (int k = 0; k < P.ND; k++) P.h_ctr[size_t(k) * P.S + bi] = (uint64_t(uint32_t(q.pos + 1 + k))) | (nonce << 32);
    maxp = std::max(maxp, q.pos - 1);
    sel |= (q.pos / kIdxPool) > kIdxTop;  // the last row (position q.pos − 1) has more complete pools than it selects
    on.push_back(&q);
  }
  const int B = int(on.size()), M = int(P.h_ids.size());
  if (!B) return;
  if (M > P.c.max_rows) qlog::fail("mtp", "draft: %d step-0 rows > %d", M, P.c.max_rows);
  int bucket = 0;
  if (sel) {
    long bk = 4096;
    while (bk < maxp + 1) bk <<= 1;
    bucket = int(std::min<long>(bk, std::max<long>(P.c.max_pos, maxp + 1)));
  }
  bool anyq = false;  // prob drafts: their q rows (the logits each was drawn from, full vocabulary) for the accept test
  for (int b = 0; b < B; b++) anyq |= on[b]->temp > 0.f;
  if (anyq) spec.qs_alloc();
  P.qs_dst = anyq && patch::on(patch::mtp_qs_side) && !sync_mode() ? spec.qs : nullptr;
  if (spec.ndraft() < P.nd_run) qlog::fail("mtp", "draft: the round loop holds %d drafts a round, the chain %d", spec.ndraft(), P.nd_run);
  P.qnd = spec.ndraft();  // (in the graph keys: P3001's copies are captured with it)
  CUDA_CHECK(cudaEventRecord(P.ev0, s));
  P.send();
  P.pf_on = patch::on(patch::mtp_l2pf) && !sync_mode();
  const bool gr = P.c.graphs && !P.eager && !sync_mode();
  const long pdl = patch::on(patch::mtp_pdl), qsd = long(reinterpret_cast<uintptr_t>(P.qs_dst));
  const int np = patch::on(patch::mtp_graph_parts) ? 2 : 1;  // P752: the front as its own graph
  const bool adapt = patch::on(patch::spec_adapt);
  // the whole chain in one program: the base (nd_run drafts), or P684 in a call of more than rule.solo sequences and
  // for a sequence's first drafts after its prompt (held row: spec_begin drafts each new sequence alone, so a round of
  // several sequences then starts with the drafts the base would make — every round of ≥ 2 the base's bits)
  // (kov > 0: a count given before drafting — the whole chain to it, one program)
  const int ke = kov > 0 ? std::min(P.nd_run, kov) : adapt ? std::min(P.nd_run, std::max(1, spec.rule.fixed)) : P.nd_run;
  std::vector<int> nk(B, ke);  // drafts each sequence keeps
  int steps = ke;              // chain steps run (step 0 included)
  // P809 spec_greedy (with P684, in its pieces only): a greedy sequence's drafts by the rule too — its q probability
  // = its argmax's (head_step's greedy_conf_rows), against rule.thg. Off, or a call of more than rule.solo sequences,
  // or the first drafts after the prompt: rule.fixed, as before. A sampled sequence's branch below is the same either way
  const bool grule = adapt && patch::on(patch::spec_greedy);
  bool anyg = false;
  for (int b = 0; b < B; b++) anyg |= !(on[b]->temp > 0.f);
  // (a given count: the greedy rows' argmax probabilities too — P809's input, for the caller's rule on these drafts)
  P.gconf = kov > 0 && grule && anyg;
  if (kov > 0 || !adapt || B > spec.rule.solo || held) {
    P.k_end = P.pf_end = ke;
    auto fwd = [&] { P.forward(M, B, sel, bucket); };
    if (gr) {
      const std::vector<long> key{B, M, ke, sel, bucket, P.head, P.kv8, P.ehs, P.pf_on, pdl, qsd, np, P.qnd, long(P.gconf),
                                  patch::hash()};
      P.graphs.run(key, np, P.c.graph_cap, s, fwd, [&](int p) { P.forward(M, B, sel, bucket, np == 1 ? -1 : p); });
    } else {
      fwd();
    }
    CUDA_CHECK(cudaMemcpyAsync(P.htok, P.TOK, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(P.hprb, P.PRB, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
  } else {
    // P684 spec_adapt (core/spec.h SpecRule): step 0, then chain step k only while some sequence's rule continues —
    // each piece its own graph, its drafts and q probabilities read back before the next is decided (every rank the
    // same values: the logits rows are gathered, the draws and the rule the same)
    P.k_end = 1, P.pf_end = P.nd_run;
    P.gconf = grule && anyg;  // (in the graph keys: a graph keeps the kernels of its capture)
    const long gcf = P.gconf;
    auto f0 = [&] { P.forward(M, B, sel, bucket); };
    if (gr) {
      const std::vector<long> key{B, M, P.nd_run, sel, bucket, P.head, P.kv8, P.ehs, P.pf_on, pdl, qsd, np, gcf, P.qnd, -1, patch::hash()};
      P.graphs.run(key, np, P.c.graph_cap, s, f0, [&](int p) { P.forward(M, B, sel, bucket, np == 1 ? -1 : p); });
    } else {
      f0();
    }
    P.get_step(0, B);
    std::vector<char> go(B);
    std::vector<float> qp(P.ND);
    auto decide = [&](int n) {  // after n drafts: which sequences draft n + 1
      bool any = false;
      for (int b = 0; b < B; b++) {
        if (nk[b] < n) { go[b] = 0; continue; }  // (stopped earlier)
        const bool smp = on[b]->temp > 0.f;
        if (smp || grule) {  // (greedy under P809: the argmax probabilities against rule.thg)
          for (int i = 0; i < n; i++) qp[i] = P.hprb[size_t(i) * P.S + b];
          go[b] = spec.rule.next(qp.data(), n, P.nd_run, !smp);
        } else {
          go[b] = n < ke;
        }
        any |= bool(go[b]);
      }
      return any;
    };
    std::fill(nk.begin(), nk.end(), 1);
    steps = 1;
    for (int k = 1; k < P.nd_run && decide(k); k++) {
      auto fk = [&] { P.chain_step(k, B), P.pf_join(); };
      if (gr) {
        const std::vector<long> key{B, k, P.nd_run, P.head, P.kv8, P.ehs, P.pf_on, pdl, qsd, gcf, P.qnd, -2, patch::hash()};
        P.graphs.run(key, 1, P.c.graph_cap, s, fk, [&](int) { fk(); });
      } else {
        fk();
      }
      P.get_step(k, B);
      for (int b = 0; b < B; b++) nk[b] += go[b];
      steps = k + 1;
    }
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *on[b];
    Spec::QDraw& w = spec.qd[q.slot];
    w.prob = q.temp > 0.f;
    if (!w.prob) continue;
    w.t = q.temp, w.tp = q.top_p, w.mp = q.min_p, w.tk = q.top_k;
    if (!P.qs_dst)  // (P3001 copied them inside the forward)
      CUDA_CHECK(cudaMemcpy2DAsync(spec.qs + size_t(q.slot) * P.qnd * P.V, size_t(P.V) * 4, P.LF + size_t(b) * P.V,
                                   size_t(P.S) * P.V * 4, size_t(P.V) * 4, steps, cudaMemcpyDeviceToDevice, s));
  }
  CUDA_CHECK(cudaEventRecord(P.ev1, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, P.ev0, P.ev1));
  P.last_ms = ms;
  for (int b = 0; b < B; b++) {  // (the base: all ND — rows past nd_run stale, the caller's cut: bind/engine.cpp dcap)
    const int n = adapt || kov > 0 ? nk[b] : P.ND;
    on[b]->drafts.resize(n), on[b]->qp.resize(n);
    for (int k = 0; k < n; k++) {
      on[b]->drafts[k] = P.htok[size_t(k) * P.S + b];
      on[b]->qp[k] = P.hprb[size_t(k) * P.S + b];
    }
  }
}

void Mtp::reset(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S || q < 0) qlog::fail("mtp", "reset: slot %d at %ld", slot, q);
  P.sl[slot] = Impl::Slot{};
  P.sl[slot].next = q;
}

void Mtp::rewind(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S) qlog::fail("mtp", "rewind: slot %d", slot);
  auto& z = P.sl[slot];
  if (z.next > q || (z.held && z.next >= q)) z.next = q, z.held = false;
}

// ---- tests -----------------------------------------------------------------------------------------------------------
const float* Mtp::t_logits(int k) const { return p_->LF + size_t(k) * p_->S * p_->V; }
const bf16* Mtp::t_g(int k) const { return p_->G + size_t(k) * p_->S * kH; }
void Mtp::t_eager(bool on) { p_->eager = on; }
void Mtp::t_eh(bool split) {
  if (split ? !p_->eh_h.k : !p_->eh.k) qlog::fail("mtp", "t_eh: that eh_proj form was not uploaded (MtpCfg::t_all)");
  p_->ehs = split;
}
void Mtp::t_nd(int n) { p_->nd_run = std::max(1, std::min(n, p_->ND)); }
void Mtp::t_kvb(bool fp8) {
  if (fp8 ? !p_->kvb8 : !p_->kvb) qlog::fail("mtp", "t_kvb: that kv_b form was not uploaded (MtpCfg::t_all)");
  p_->kv8 = fp8;
}
void Mtp::t_head(int h) {
  if (h == kMtpHeadNvfp4 && !p_->lmq.w) qlog::fail("mtp", "t_head: no NVFP4 copy (MtpCfg::head)");
  p_->head = h;
}
double Mtp::t_last_ms() const { return p_->last_ms; }

}  // namespace glm53f
