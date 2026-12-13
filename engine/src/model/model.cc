// model.cc — the GLM-5.3-Flash engine on this rank (contract: model.h): buffers, caches (core/cache), the step's host
// inputs and scheduling (eager base; derived: decode path with side streams / prefetch / graph parts, prefill lanes +
// sequence parallel), the KDA verify records, the drafter hooks.
//
// Decided here (stage 3, 11-30):
//   · prefill chunk: max_rows (default 8192). Per row the activations take ~330 KB (QLAT / OLAT 32 KB each, R 32 KB,
//     QKV 24 KB, …) + MoE scratch ~82 KB + mHC 6.4 KB → ~3.4 GiB at 8192 rows; the indexer's prefill workspace is
//     fixed (≤ 1 GiB, idx_select runs passes of the rows it holds: ~1.08 MB a row at 1M context).
//   · indexer wq_b replicated (the default; upstream: replicated): 12.6 MB a layer read on both ranks at decode
//     (~50 µs a DSA layer at 250 GB/s, estimate) — a column split would add an all-gather of q (32 × 128 bf16 a row) per
//     layer, i.e. one more collective (~8 µs) for ~25 µs of bytes: not worth its complexity before measurement.
//   · lm_head logits fp32 (lossless; the reference's bf16 logits are a rounding of these).
//   · caches (KV FP8, split by position; decided 11-30): MLA latent rows fp8_ds_mla (528 B: 512 e4m3 + 4 fp32 scales) only on
//     the owner of their 256-token page (rank (t >> 8) & 1, the indexer's pages), indexer pooled keys 132 B per 4 tokens
//     in the same pages, the indexer ring a state blob (8 KiB a slot a layer), KDA S + conv blobs with record-mode
//     verify rows (core/cache.h: commit stores keep, the next verify replays it). 3,366 B a token a rank with the
//     drafter's layer.
//   · MLA under the split: each rank attends all 64 heads over the selected tokens it owns → bf16 partial (o / l) + lse
//     → the peer's 32 heads' half sent to it (an all-gather of half pieces, 32 KiB a row) → the exact fp32 merge of this
//     rank's heads. The absorbed q of all 64 heads: decode kind = own heads + a q_lat all-gather (32 KiB a row; fewer
//     bytes than the other half of q_b + W_UK); prefill = q_b / kv_b whole (P2015: at 128K 2984 → 2841 ms a chunk).
//     (batch 2) Prefill chunks merge in V space: W_UV of all 64 heads on this rank's partial (kv_b whole, always
//     loaded: +0.17 GiB a rank when P2015 is off), the peer's 32 heads exchanged at 16 KiB a row, mla_merge_v → V.
//   · (session 2) the drafter's kept rows of a verify that no draft() took (a copy round that goes on, a round without
//     drafting) are fed at the next step, before their hidden rows are overwritten (not at commit: a round's draft()
//     writes them itself — feeding them there too would run the drafter's front twice a round); held rows are fed at
//     verify steps too.
//   · (session 2) the DFlash2 drafter (model/dflash.h), beside the MTP: EngineCfg::drafter picks it at init. The target
//     writes its aux rows (layer.cc dfl.aux after layers 5 14 24 33 42's FFN post); plain / prefill steps feed them to the
//     drafter's context right after the step, a verify's kept rows go with the next draft() (or, when no draft() takes
//     them, are fed at the next step before its aux rows overwrite them).
#include "model/model.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "core/iface.h"
#include "core/log.h"
#include "core/stage.h"
#include "kernels/misc/misc.h"
#include "kernels/vision/vision.h"
#include "model/layer.h"
#include "model/patches.h"

#if __has_include("model/mtp.cc")
#define GLM53F_MTP 1
#else
#define GLM53F_MTP 0
#endif

namespace glm53f {

namespace {
template <class T>
T* dmalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
constexpr long kSlack = 64;  // positions mapped past a reservation (core/cache.h)
double mem_free_local() {  // MemAvailable (GiB): GB10's driver takes page cache back for CUDA memory
  std::ifstream f("/proc/meminfo");
  std::string k, unit;
  long v = 0;
  while (f >> k >> v >> unit)
    if (k == "MemAvailable:") return double(v) / (1 << 20);
  return 0.0;
}
// [rank 0's v, rank 1's v]: one 4-byte all-gather on s (both ranks call it; the copies on s too — a legacy-stream copy
// does not order with the non-blocking stream)
std::array<float, 2> both_ranks(Comm& c, float v, cudaStream_t s) {
  std::array<float, 2> h{v, v};
  float* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, 3 * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(d + 2, &v, sizeof v, cudaMemcpyHostToDevice, s));
  c.all_gather_f32(d + 2, d, 1, s);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d, 2 * sizeof(float), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(d));
  return h;
}
// idx_select's max_pos of a step: rounded up so that a decode graph serves 16K positions (the lists are exact, the
// bound only sizes the grid / workspace)
int pos_bucket(int p, long cap) { return int(std::min<long>(((long(p) >> 14) + 1) << 14, cap)); }
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  // P3301 asked (the binding: the MTP + patch dflash2 on this rank): decided below, where the ranks agree
  const bool ask = c_.pick && c_.mtp && c_.drafter == kDraftMtp;
  c_.pick = false;
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < 1 || c_.ndraft < 1 || c_.ndraft > kDflMaxDraft ||
      c_.drafter < kDraftMtp || c_.drafter > kDraftBoth)
    qlog::fail("model", "config: %d slots, ctx %ld, %d rows, %d logit rows, %d drafts, drafter %d", c_.slots, c_.ctx,
               c_.max_rows, c_.logit_rows, c_.ndraft, c_.drafter);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  qlog::info("model", "rank %d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port);
  pc_ = std::make_unique<CommP>(*comm_);
  // the DFlash2 checkpoint folder: init's draft_dir, G53_DFLASH_DIR, the folder of G53_DFLASH2 (the launcher's mount of
  // its model.safetensors: server/model.py EXTRA_FILES), else beside the target's checkpoint
  std::string dfl_dir;
  {
    const char* e = std::getenv("G53_DFLASH_DIR");
    const char* f = std::getenv("G53_DFLASH2");
    const std::string ff = f ? f : "";
    dfl_dir = !c_.draft_dir.empty() ? c_.draft_dir : e && *e ? std::string(e)
              : ff.rfind('/') != std::string::npos ? ff.substr(0, ff.rfind('/'))
              : c_.model_dir + "/../GLM-5.3-Flash-DFlash2";
  }
  if (c_.mtp && c_.drafter == kDraftMtp) {
    // P3301: the block drafter beside the MTP only when every rank asks for it and has its files — one 4-byte gather
    // on every rank whatever its own patch state (a rank without the files, or with the patch off, decides for both)
    const bool have = ask && !::access((dfl_dir + "/model.safetensors").c_str(), R_OK) &&
                      !::access((dfl_dir + "/config.json").c_str(), R_OK);
    const auto h = both_ranks(*comm_, have ? 1.f : 0.f, s_);
    if (h[0] > 0.f && h[1] > 0.f) c_.pick = true, c_.drafter = kDraftBoth;
    else if (ask)
      qlog::warn("dflash", "rank %d · patch dflash2 is on but %s — the MTP alone", c_.rank,
                 have ? "the other rank has it off or lacks the drafter's files"
                      : (dfl_dir + "/{config.json,model.safetensors} is not readable here").c_str());
  }
  // the MTP's drafts a round: ndraft, within its own count when one is given (mtp_ndraft: ndraft is the round loop's
  // most — the block drafter's) or implied (beside the block drafter, or a count only the block drafter makes: 5)
  const int mtp_nd = std::min({c_.ndraft, kMtpMaxDraft,
                               c_.mtp_ndraft > 0 ? c_.mtp_ndraft
                               : c_.pick || c_.ndraft > kMtpMaxDraft ? kMtpDrafts : kMtpMaxDraft});
  load();

  // ---- workspaces (load time, whatever the patch state)
  const int MR = c_.max_rows;
  mhc::reserve(MR);
  gws_[0] = gemm_ws_alloc(MR, 8192, 6144);
  for (int i = 1; i < 4; i++) gws_[i] = gemm_ws_alloc(kDecMaxRows, 8192, 6144);
  msc_ = moe::moe_scratch(MR, s_);
  CUDA_CHECK(cudaMalloc(&mla_ws_, mla_ws_bytes()));
  CUDA_CHECK(cudaMemset(mla_ws_, 0, mla_ws_bytes()));

  // ---- caches
  if (patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank);
  // MLA latent rows fp8_ds_mla (528 B), split by position as the indexer's pages: a 256-token page on rank (t >> 8) & 1
  k_mla_ = cache_->pos_kind("mla", kMlaRowFp8, kDsaLayers, 1, 256, 2);
  k_idx_ = cache_->pos_kind("idx", size_t(kIdxKeyBytes) + 4, kDsaLayers, kIdxPool, kIdxPagePools, 2);
  k_ring_ = cache_->state_kind("ring", size_t(kIdxRing) * 2 * kIdxDim * 2, kDsaLayers);
  k_kda_ = cache_->state_kind("kda", kda_state_bytes(), kKdaLayers, 0, kda_rec_row_bytes(), kKdaRecRows);
#if GLM53F_MTP
  if (c_.mtp && (c_.drafter & kDraftMtp)) {  // the drafter: its caches with the target's, its layer 45
    MtpCfg mc;
    mc.rank = c_.rank, mc.tp = 2, mc.slots = c_.slots, mc.max_pos = c_.ctx, mc.ndraft = mtp_nd;
    // the checkpoint's own forms (decided 11-30): the target's MXFP8 lm_head, kv_b MXFP8 as stored, W4A16 experts
    mc.head = patch::on(patch::mtp_nvfp4_head) ? kMtpHeadNvfp4 : kMtpHeadTarget;
    mc.kvb_fp8 = true;
    MtpShared sh;
    sh.embed = emb_, sh.vocab_off = c_.rank * kVocabHalf, sh.vocab_rows = kVocabHalf, sh.vocab = kVocab;
    sh.lm_head = &lm_, sh.comm = pc_.get(), sh.s = s_;
    mtp_ = new Mtp(mc, sh);
    mtp_->declare(*cache_);
    mtp_->upload(*w_);
  }
#else
  if (c_.mtp && (c_.drafter & kDraftMtp)) qlog::warn("mtp", "the drafter (model/mtp.cc) is not in this build: no drafts");
#endif
  if (c_.mtp && (c_.drafter & kDraftDflash)) {  // the DFlash2 drafter: its ring with the target's caches
    DflCfg dc;
    dc.rank = c_.rank, dc.tp = 2, dc.slots = c_.slots;
    dc.ndraft = c_.pick ? kDflBlock - 1 : std::min(c_.ndraft, kDflMaxDraft);
    dc.dir = dfl_dir;
    dc.head_nvfp4 = patch::on(patch::mtp_nvfp4_head);  // the draft head form the MTP uses (P801)
    dc.w4 = patch::on(patch::dflash_w4);
    DflShared sh;
    sh.embed = emb_, sh.vocab_off = c_.rank * kVocabHalf, sh.vocab_rows = kVocabHalf, sh.vocab = kVocab;
    sh.lm_head = &lm_, sh.W = w_.get(), sh.comm = pc_.get(), sh.s = s_;
    dfl_ = new Dflash(dc, sh);
    dfl_->declare(*cache_);
    dfl_->upload();
  }
  active_ = mtp_ ? kDraftMtp : dfl_ ? kDraftDflash : 0;
  mtp_nd_ = mtp_nd;
  if (dfl_) dfl_rule_init();  // P3303's thresholds (model/dfl_pick.cc)
  both_ = c_.pick && mtp_ && dfl_;
  if (both_) both_init();  // P3301 (model/dfl_pick.cc)
  {  // the indexer's select workspace: decode-kind rows at the context, prefill passes in ≤ 1 GiB
    const size_t dec = idx_ws_bytes(std::min(MR, kDecMaxRows), int(c_.ctx), 2, false);
    const size_t pr1 = idx_ws_bytes(1, int(c_.ctx), 2, true);
    const size_t pf = std::min<size_t>(idx_ws_bytes(MR, int(c_.ctx), 2, true), std::max<size_t>(pr1, size_t(1) << 30));
    idx_ws_bytes_ = std::max(dec, pf);
    k_idxws_ = cache_->workspace("idx_select", idx_ws_bytes_, 1, 1);
  }
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same choice on both ranks
                // (the node with less free memory decides); kv_pool_init sizes it by the free memory (the server)
    const auto f = both_ranks(*comm_, float(mem_free_local()), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 16;
    if (double(want) * 2 / 1024 > double(std::min(f[0], f[1])) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 16;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  idx_ws_ = cache_->ws(k_idxws_, 0);
#if GLM53F_MTP
  if (mtp_) mtp_->bind(*cache_);
#endif
  if (dfl_) dfl_->bind(*cache_);
  hold_ = dmalloc<bf16>(size_t(c_.slots) * kHidden);
  hold_pos_.assign(c_.slots, -1);
  cache_->flush = [this](const std::vector<int>& sl, cudaStream_t) { flush_kda(sl); };
  {  // the KDA state / record tables [layer][slot]
    const int S = c_.slots;
    std::vector<KdaState> st(size_t(kKdaLayers) * S);
    std::vector<KdaRec> rc(size_t(kKdaLayers) * S);
    for (int l = 0; l < kKdaLayers; l++) {
      const StateView v = cache_->state(k_kda_, l);
      const RecView r = cache_->rec(k_kda_, l);
      for (int s = 0; s < S; s++) {
        st[size_t(l) * S + s] = kda_state_at(v.page(s, 0));
        rc[size_t(l) * S + s] = kda_rec_at(r.at(s, 0));
      }
    }
    d_kst_tbl_ = dmalloc<KdaState>(st.size()), d_krec_tbl_ = dmalloc<KdaRec>(rc.size());
    CUDA_CHECK(cudaMemcpy(d_kst_tbl_, st.data(), st.size() * sizeof(KdaState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_krec_tbl_, rc.data(), rc.size() * sizeof(KdaRec), cudaMemcpyHostToDevice));
    d_fst_ = dmalloc<KdaState*>(size_t(kKdaLayers) * S), d_frec_ = dmalloc<KdaRec*>(size_t(kKdaLayers) * S);
    d_fn_ = dmalloc<int>(S);
  }
  alloc_buffers();
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 8, 3, 230});
  cache_->streams({s_, prog_.side(1), prog_.side(2), prog_.side(3)});
  hist_.assign(c_.slots, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  qlog::ok("model", "rank %d ready · %d slots × %ld positions · %d rows a step · %d logit rows · KV pool %zu chunks",
           c_.rank, c_.slots, c_.ctx, MR, c_.logit_rows, cache_->total_chunks());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
#if GLM53F_MTP
  delete mtp_;
  mtp_ = nullptr;
#endif
  delete dfl_;
  dfl_ = nullptr;
  if (aux_) cudaFree(aux_);
  if (paux_) cudaFree(paux_);
  cache_.reset();
  pool_.reset();
  si_.destroy();
  for (auto& w : L_) {
    if (!w) continue;
    for (GemmLin* g : {&w->qkv, &w->o, &w->qkva, &w->qb, &w->qbf, &w->dso, &w->gu, &w->down}) gemm_free(*g);
    if (w->kvbf) cudaFree(w->kvbf), w->kvb = nullptr;
    for (Lin* l : {&w->b, &w->fa, &w->fb, &w->ga, &w->gb, &w->iwq, &w->iwk, &w->igate}) lin_free(*l);
    mhc::release(w->mix_attn), mhc::release(w->mix_ffn);
    if (w->experts) moe::moe_free(w->experts);
    for (void* p : {(void*)w->qa_norm, (void*)w->kva_norm, (void*)w->kvb, (void*)w->router, (void*)w->bias,
                    (void*)w->idx.wp, (void*)w->idx.ln_w, (void*)w->idx.ln_b, (void*)w->idx.ape})
      if (p) cudaFree(p);
  }
  gemm_free(lm_);
  for (auto& g : gws_) gemm_ws_free(g);
  if (msc_) moe::moe_scratch_free(msc_);
  for (void* p : {(void*)emb_, (void*)norm_w_, (void*)hold_, mla_ws_, (void*)d_kst_tbl_, (void*)d_krec_tbl_, (void*)d_fst_,
                  (void*)d_frec_, (void*)d_fn_})
    if (p) cudaFree(p);
  if (b_) {
    Bufs& b = *b_;
    for (void* p : {(void*)b.E, (void*)b.R, (void*)b.X, (void*)b.O, (void*)b.PO, (void*)b.CO, (void*)b.QKV, (void*)b.BT,
                    (void*)b.FA, (void*)b.GA, (void*)b.GF, (void*)b.GZ, (void*)b.CORE, (void*)b.AQ, (void*)b.AQS,
                    (void*)b.SQ, (void*)b.SQS, (void*)b.SH, (void*)b.QKA, (void*)b.QC, (void*)b.KVN, (void*)b.QB,
                    (void*)b.QI, (void*)b.KR, (void*)b.IG, (void*)b.IW, (void*)b.WQ, (void*)b.Q8, (void*)b.CAND,
                    (void*)b.CAND2, (void*)b.IDX, (void*)b.CNT, (void*)b.QLAT, (void*)b.OLAT, (void*)b.V, (void*)b.HN, (void*)b.QX,
                    (void*)b.PART, (void*)b.LSE, (void*)b.LX,
                    (void*)b.HR, (void*)b.LOGH, (void*)b.LOG, (void*)b.IDS_T, (void*)b.WTS_T})
      if (p) cudaFree(p);
  }
  for (auto& [n, t] : taps_) cudaFree(t.d);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
}

void Engine::alloc_buffers() {
  b_ = std::make_unique<Bufs>();
  Bufs& b = *b_;
  const size_t MR = c_.max_rows, LR = c_.logit_rows, H = kHidden;
  b.E = dmalloc<bf16>(MR * H), b.R = dmalloc<bf16>(MR * 4 * H), b.X = dmalloc<bf16>(MR * H), b.O = dmalloc<bf16>(MR * H);
  b.PO = dmalloc<float>(MR * 4), b.CO = dmalloc<float>(MR * 16);
  b.QKV = dmalloc<bf16>(MR * kKdaQKV), b.BT = dmalloc<bf16>(MR * kKdaH), b.FA = dmalloc<bf16>(MR * 128);
  b.GA = dmalloc<bf16>(MR * 128), b.GF = dmalloc<bf16>(MR * kKdaP), b.GZ = dmalloc<bf16>(MR * kKdaP);
  b.CORE = dmalloc<bf16>(MR * kKdaP);
  b.AQ = dmalloc<uint8_t>(MR * 6144), b.AQS = dmalloc<uint8_t>(MR * 192);
  b.SQ = dmalloc<uint8_t>(MR * 1024), b.SQS = dmalloc<uint8_t>(MR * 32), b.SH = dmalloc<bf16>(MR * H);
  b.QKA = dmalloc<bf16>(MR * 2048), b.QC = dmalloc<bf16>(MR * 1536), b.KVN = dmalloc<bf16>(MR * 512);
  b.QB = dmalloc<bf16>(MR * 16384), b.QI = dmalloc<bf16>(MR * 4096), b.KR = dmalloc<bf16>(MR * 128);
  b.IG = dmalloc<bf16>(MR * 128), b.IW = dmalloc<float>(MR * 32), b.WQ = dmalloc<float>(MR * 32);
  b.Q8 = dmalloc<uint8_t>(MR * 4096), b.CAND = dmalloc<IdxCand>(MR * kIdxList), b.CAND2 = dmalloc<IdxCand>(MR * 2 * kIdxList);
  b.IDX = dmalloc<int>(MR * kIdxLd), b.CNT = dmalloc<int>(MR);
  b.QLAT = dmalloc<bf16>(MR * 32 * 512), b.OLAT = dmalloc<bf16>(MR * 32 * 512), b.V = dmalloc<bf16>(MR * 8192);
  b.QX = dmalloc<bf16>(MR * 64 * 512), b.PART = dmalloc<bf16>(MR * 64 * 512);
  b.LSE = dmalloc<float>(MR * 64), b.LX = dmalloc<float>(MR * 64);
  b.HN = dmalloc<bf16>(MR * H), b.HR = dmalloc<bf16>(LR * H);
  b.LOGH = dmalloc<float>(LR * kVocabHalf), b.LOG = dmalloc<float>(LR * kVocab);
  b.IDS_T = dmalloc<int>(MR * 8), b.WTS_T = dmalloc<float>(MR * 8);
  HN_ = b.HN, LOG_ = b.LOG;
  if (dfl_) aux_ = dmalloc<bf16>(MR * kDflAux * H);
  // the step's inputs: the decode-size row arrays first (a graph step copies one prefix), then the prefill-size ones
  const size_t S = c_.slots, D = kDecMaxRows;
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, S * sizeof(IdxSeq), S * 4, LR * 4, kKdaLayers * S * sizeof(void*),
            kKdaLayers * S * sizeof(void*), kMaxLanes * sizeof(IdxSeq), kMaxLanes * 2 * 4, MR * 4, MR * 4, MR * 4});
  d_ss_ = reinterpret_cast<int*>(si_.at(3));
  d_iseq_ = reinterpret_cast<IdxSeq*>(si_.at(4));
  d_npend_ = reinterpret_cast<int*>(si_.at(5));
  d_lr_ = reinterpret_cast<int*>(si_.at(6));
  d_kst_ = reinterpret_cast<KdaState**>(si_.at(7));
  d_krec_ = reinterpret_cast<KdaRec**>(si_.at(8));
  d_liseq_ = reinterpret_cast<IdxSeq*>(si_.at(9));
  d_lss_ = reinterpret_cast<int*>(si_.at(10));
}

MlaCache Engine::mla_cache(int l) const {
  // this rank's rows: local token u = ((t >> 9) << 8) | (t & 255) of slot s at base + s·stride + u·528 (core/cache: a
  // split kind's local pages contiguous a slot, the slot stride a whole number of pages)
  const long p_own = 256L * c_.rank;
  uint8_t* b0 = cache_->row_at(k_mla_, l, 0, p_own);
  MlaCache m;
  m.kv = b0, m.split = 2, m.rank = c_.rank, m.fp8 = true;
  if (c_.slots > 1) {
    const long long st = cache_->row_at(k_mla_, l, 1, p_own) - b0;
    if (st % kMlaRowFp8) qlog::fail("model", "latent cache stride %lld not whole rows", st);
    m.slot_rows = long(st / kMlaRowFp8);
  } else {
    m.slot_rows = long((c_.ctx + kSlack) / 2 + 512);
  }
  return m;
}
IdxCache Engine::idx_cache(int l) const {
  // this rank's local pages of slot s at base + s · stride (core/cache.h: a split kind's page g on rank g % 2 at local
  // page g / 2; the stride a whole number of pages)
  uint8_t* b0 = cache_->row_at(k_idx_, l, 0, long(kIdxPagePools) * kIdxPool * c_.rank);
  IdxCache c;
  c.pool = b0;
  c.ring = reinterpret_cast<bf16*>(cache_->state(k_ring_, l).base);
  c.rank = c_.rank, c.nrank = 2;
  if (c_.slots > 1) {
    uint8_t* b1 = cache_->row_at(k_idx_, l, 1, long(kIdxPagePools) * kIdxPool * c_.rank);
    const long long st = b1 - b0;
    if (st % kIdxPage) qlog::fail("model", "indexer cache stride %lld not whole pages", st);
    c.slot_pages = long(st / kIdxPage);
  } else {
    c.slot_pages = long((c_.ctx + kSlack) / (kIdxPool * kIdxPagePools) + 2);
  }
  return c;
}

// ---- the step ---------------------------------------------------------------------------------------------------
const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows, bool prefill,
                          bool verify) {
  const int B = int(slot.size()), M = int(ids.size()), S = c_.slots;
  const bool nolog = no_logits;  // (P4006: this step only — cleared before anything can fail)
  no_logits = false;
  if (B < 1 || B > S || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos.size()) != M)
    qlog::fail("step", "%d sequences, %d rows, %zu starts, %zu positions", B, M, ss.size(), pos.size());
  if (M > c_.max_rows || (!prefill && M > kDecMaxRows) || (verify && prefill))
    qlog::fail("step", "%d rows (%s%s)", M, prefill ? "prefill" : "decode", verify ? ", verify" : "");
  std::vector<char> seen(S, 0);
  std::vector<long> end(B);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (verify && n > kMaxSeqRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows", b, sl, n);
    seen[sl] = 1;
    const int p0 = pos[ss[b]];
    if (p0 != hist_[sl]) qlog::fail("step", "slot %d: first position %d, history %ld", sl, p0, hist_[sl]);
    for (int j = 1; j < n; j++)
      if (pos[ss[b] + j] != p0 + j) qlog::fail("step", "slot %d: positions not consecutive", sl);
    if (p0 + n > c_.ctx) qlog::fail("step", "slot %d: position %d past the context %ld", sl, p0 + n - 1, c_.ctx);
    end[b] = p0 + n;
    mp = std::max(mp, p0 + n - 1);
  }
  // pending verify rows of these slots go into the states first (a plain / prefill step advances them itself)
  if (!verify) {
    std::vector<int> fl;
    for (int sl : slot)
      if (cache_->rec_pending(k_kda_, sl)) fl.push_back(sl);
    if (!fl.empty()) flush_kda(fl);
  }
  cache_->reserve(slot, end, s_);  // (KvFull before anything changed)
  if (both_) {
    // P3301: the kept rows of the last verify that no draft() took, for the block drafter's context (written now, kept
    // aside, or a gap — model/dfl_pick.cc); the MTP's part below
    if (mrows_open_) both_kept();
  } else if (dfl_ && active_ == kDraftDflash && mrows_open_) {
    // the kept rows of the last verify that no draft() took: into the DFlash2 context before this step's aux rows
    // overwrite them (positions only: its context needs no next token)
    std::vector<DflRows> rws;
    for (const MtpRows& m : mrows_)
      if (m.n > 0) rws.push_back(DflRows{m.slot, m.pos0, m.n, m.row});
    for (MtpRows& m : mrows_) m.pos0 += m.n, m.n = 0, m.next.clear();
    mrows_open_ = false;
    if (!rws.empty()) dfl_->feed(aux_, rws);
  }
#if GLM53F_MTP
  if (mtp_ && !(both_ && dforce_ == 1)) {  // (P3301 tests, every sequence on DFlash2: the MTP's caches are not kept)
    // the kept rows of the last verify that no draft() took (a copy round that goes on, a round without drafting):
    // into the drafter before this step overwrites their hidden rows — the last one's next token is this step's first
    // when its slot is in the step, else it is held (as a prompt's last row)
    if (mrows_open_) {
      std::vector<MtpRows> rws;
      for (MtpRows& m : mrows_) {
        if (m.n < 1 || hold_pos_[m.slot] >= 0) continue;
        MtpRows r = m;
        m.pos0 += m.n, m.n = 0, m.next.clear();  // (a later draft() of the slot: from the held row)
        int nx = -1;
        for (int b = 0; b < B; b++)
          if (slot[b] == m.slot && pos[ss[b]] == m.pos0 + m.n) nx = ids[ss[b]];
        r.next.push_back(nx);
        if (nx < 0) {
          hold_pos_[m.slot] = m.pos0 + m.n - 1;
          CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(m.slot) * kHidden, HN_ + size_t(m.row + m.n - 1) * kHidden,
                                     kHidden * 2, cudaMemcpyDeviceToDevice, s_));
        }
        rws.push_back(std::move(r));
      }
      mrows_open_ = false;
      if (!rws.empty()) mtp_->feed(HN_, kHidden, rws, false);
    }
    // a slot's held row (the last of its previous plain / prefill step, or of unconsumed kept rows) gets its next
    // token: this step's first
    std::vector<MtpRows> rws;
    for (int b = 0; b < B; b++) {
      const int sl = slot[b];
      if (hold_pos_[sl] < 0 || hold_pos_[sl] != pos[ss[b]] - 1) continue;
      MtpRows r;
      r.slot = sl, r.pos0 = int(hold_pos_[sl]), r.n = 1, r.row = sl, r.next = {ids[ss[b]]};
      rws.push_back(r);
      hold_pos_[sl] = -1;
    }
    if (!rws.empty()) mtp_->feed(hold_, kHidden, rws, false);
    if (verify)
      for (int sl : slot) hold_pos_[sl] = -1;
  }
#endif
  // the step's host arrays
  M_ = M, B_ = B, prefill_ = prefill, verify_ = verify;
  // P4004: the rows' kind, not the kernels', decides (NVIDIA's recipe: A4 for prompt tokens only)
  const bool prompt_rows = next_kind == kPrompt || next_kind == kLast || (next_kind < 0 && prefill);
  a16_ = !prompt_rows && patch::on(patch::moe_dec_a16);
  ids_ = ids, pos_ = pos, slot_ = slot, ss_ = ss;
  maxpos_ = pos_bucket(mp, c_.ctx + kSlack);
  rslot_.resize(M), iseq_.resize(B), npend_.assign(B, 0);
  for (int b = 0; b < B; b++) {
    for (int m = ss[b]; m < ss[b + 1]; m++) rslot_[m] = slot[b];
    iseq_[b] = IdxSeq{slot[b], pos[ss[b]], ss[b], ss[b + 1] - ss[b]};
    if (verify) npend_[b] = cache_->rec_pending(k_kda_, slot[b]);
  }
  lr_.clear();
  if (nolog) {  // P4006: no logit rows (R_ 0: head.lm returns at once, no logits gather)
    if (all_logits || !rows.empty() || verify) qlog::fail("step", "a step without logits given logit rows");
  } else if (all_logits) {
    if (M > c_.logit_rows) qlog::fail("step", "%d logit rows > %d", M, c_.logit_rows);
    for (int m = 0; m < M; m++) lr_.push_back(m);
  } else if (!rows.empty()) {
    for (int r : rows)
      if (r < 0 || r >= M) qlog::fail("step", "logit row %d of %d", r, M);
    lr_ = rows;
  } else {
    for (int b = 0; b < B; b++) lr_.push_back(ss[b + 1] - 1);
  }
  if (int(lr_.size()) > c_.logit_rows) qlog::fail("step", "%zu logit rows > %d", lr_.size(), c_.logit_rows);
  R_ = int(lr_.size());
  for (int r : vrows_)  // vision hook: given embeddings in prompt steps (any kind but verify), rows of this step
    if (verify || r < 0 || r >= M) qlog::fail("step", "given embedding row %d (M %d, verify %d)", r, M, verify);
  run_step();
  nv_ = 0, vemb_ = nullptr, vrows_.clear();
  if (verify) {  // the replayed records are in the states; the new rows wait for commit()
    cache_->rec_applied(k_kda_, slot);
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b];
  } else {
    for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
#if GLM53F_MTP
    if (mtp_) {  // the drafter's caches for these rows; a last row with no next token yet is held (drafter + hold_)
      std::vector<MtpRows> rws(B);
      for (int b = 0; b < B; b++) {
        MtpRows& r = rws[b];
        r.slot = slot[b], r.pos0 = pos[ss[b]], r.n = ss[b + 1] - ss[b], r.row = ss[b];
        r.next.assign(ids.begin() + ss[b] + 1, ids.begin() + ss[b + 1]);
        const int nx = b < int(next_after.size()) ? next_after[b] : -1;
        r.next.push_back(nx);
        hold_pos_[slot[b]] = nx < 0 ? end[b] - 1 : -1;
        if (nx < 0)
          CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(slot[b]) * kHidden, HN_ + size_t(ss[b + 1] - 1) * kHidden,
                                     kHidden * 2, cudaMemcpyDeviceToDevice, s_));
      }
      mtp_->feed(HN_, kHidden, rws, prefill);
    }
#endif
    if (dfl_) {  // the DFlash2 context of these rows (aux rows; its last kWin − 1 a sequence)
      if (both_)  // (rows kept aside first: older positions before these — a long step would wrap the ring over them)
        for (int b = 0; b < B; b++) pend_flush(slot[b]);
      std::vector<DflRows> rws(B);
      for (int b = 0; b < B; b++) rws[b] = DflRows{slot[b], pos[ss[b]], ss[b + 1] - ss[b], ss[b]};
      dfl_->feed(aux_, rws);
      if (both_)
        for (int b = 0; b < B; b++) dfl_end_[slot[b]] = end[b];
    }
  }
  next_after.clear();
  next_kind = -1;
  return b_->LOG;
}

void Engine::put_logits(const float* rows, int R) {
  if (R < 1 || R > c_.logit_rows) qlog::fail("step", "%d logit rows given (≤ %d)", R, c_.logit_rows);
  if (rows != b_->LOG)
    CUDA_CHECK(cudaMemcpyAsync(b_->LOG, rows, size_t(R) * kVocab * 4, cudaMemcpyDeviceToDevice, s_));
  R_ = R;
}

void Engine::run_step() {
  const int M = M_, B = B_;
  // the scheduling: decode path (sides, prefetch, graph parts), prefill lanes (+ SP), else the eager table
  enum { kEager, kDec, kLanes } mode = kEager;
  PMode pm;
  const bool dec_kind = !prefill_;
  if (!taps_on_ && !sync_mode()) {
    if (!nv_ && decode_path(M, dec_kind, 64, patch::on(patch::conc_rows), std::min(c_.logit_rows, kDecMaxRows)) &&
        M <= kDecMaxRows) {
      mode = kDec;
      pm.sides = patch::on(patch::dec_sides), pm.l2pf = patch::on(patch::l2pf), pm.nside = 3;
      if (patch::on(patch::graph_split)) pm.cuts = prog_.auto_cuts(2, 3.0);
    } else if (prefill_ && B == 1 && M >= 1024 && patch::on(patch::pf_lanes)) {
      const char* e = std::getenv("G53_PF_LANES");
      const int want = std::clamp(e && *e ? std::atoi(e) : 4, 2, kMaxLanes);
      lanes_.plan(M, want, 128);
      if (lanes_.n() >= 2) {
        mode = kLanes;
        pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);
      }
    }
  }
  // lane sub-steps (one sequence)
  liseq_.clear(), lss_.clear(), lane_maxpos_.clear();
  if (mode == kLanes)
    for (int k = 0; k < lanes_.n(); k++) {
      const int o = lanes_.off(k), n = lanes_.rows(k);
      liseq_.push_back(IdxSeq{slot_[0], pos_[o], 0, n});
      lss_.push_back(0), lss_.push_back(n);
      lane_maxpos_.push_back(pos_bucket(pos_[o + n - 1], c_.ctx + kSlack));
    }
  // inputs: the decode-size row arrays for M ≤ 128, else the prefill-size ones
  const bool small = M <= kDecMaxRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 11));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 12));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 13));
  const int S = c_.slots;
  std::vector<KdaState*> kst(size_t(kKdaLayers) * S, nullptr);
  std::vector<KdaRec*> krc(size_t(kKdaLayers) * S, nullptr);
  for (int l = 0; l < kKdaLayers; l++)
    for (int b = 0; b < B; b++) {
      kst[size_t(l) * S + b] = d_kst_tbl_ + size_t(l) * S + slot_[b];
      krc[size_t(l) * S + b] = d_krec_tbl_ + size_t(l) * S + slot_[b];
    }
  std::vector<StepInputs::Up> up = {
      {d_ids_, ids_.data(), size_t(M) * 4},
      {d_pos_, pos_.data(), size_t(M) * 4},
      {d_rslot_, rslot_.data(), size_t(M) * 4},
      {d_ss_, ss_.data(), size_t(B + 1) * 4},
      {d_iseq_, iseq_.data(), size_t(B) * sizeof(IdxSeq)},
      {d_npend_, npend_.data(), size_t(B) * 4},
      {d_lr_, lr_.data(), size_t(R_) * 4},
      {d_kst_, kst.data(), kst.size() * sizeof(void*)},
      {d_krec_, krc.data(), krc.size() * sizeof(void*)},
      {d_liseq_, liseq_.data(), liseq_.size() * sizeof(IdxSeq)},
      {d_lss_, lss_.data(), lss_.size() * 4},
  };
  if (mode == kDec && patch::on(patch::step_graph)) {
    si_.send_pinned(up.data(), int(up.size()), size_t(si_.at(11) - si_.base()), s_);
  } else {
    si_.send(up.data(), int(up.size()), s_);
  }
  if (taps_on_) {
    tap_rows_ = M;
    for (auto& [n, t] : taps_) t.shape.clear();  // (stale taps: not returned)
  }
  chk_begin(s_);
  const auto& P = prog_.plan(M, pm);
  if (mode == kDec && patch::on(patch::step_graph)) {
    prog_.run(P, &graphs_, {M, B, R_, long(verify_), long(prefill_), long(maxpos_), long(a16_)},
              patch::on(patch::graph_cache) ? 256 : 32);
  } else {
    prog_.exec(P);
  }
  const auto c = prog_.count(P);
  char b[256];
  std::snprintf(b, sizeof b, "M %d · %s · %d parts · %d runs (%d side) · %d collectives (%d async, %d rs) · %d SP gathers",
                M, mode == kDec ? "decode path" : mode == kLanes ? "lanes" : "eager", c.parts, c.runs, c.side_runs,
                c.colls, c.async, c.rs, c.gathers);
  info_ = b;
  if (std::getenv("G53_PLAN_DESC")) desc_ = prog_.describe(P);
}

void Engine::flush_kda(const std::vector<int>& slots) {
  const int B = int(slots.size()), S = c_.slots;
  if (!B) return;
  std::vector<KdaState*> st(size_t(kKdaLayers) * B);
  std::vector<KdaRec*> rc(size_t(kKdaLayers) * B);
  std::vector<int> n(B);
  for (int b = 0; b < B; b++) {
    n[b] = cache_->rec_pending(k_kda_, slots[b]);
    for (int l = 0; l < kKdaLayers; l++) {
      st[size_t(l) * B + b] = d_kst_tbl_ + size_t(l) * S + slots[b];
      rc[size_t(l) * B + b] = d_krec_tbl_ + size_t(l) * S + slots[b];
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_fst_, st.data(), st.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_frec_, rc.data(), rc.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_fn_, n.data(), B * 4, cudaMemcpyHostToDevice, s_));
  kda_commit(d_fst_, d_frec_, d_fn_, kKdaLayers, B, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host vectors)
  cache_->rec_applied(k_kda_, slots);
}

void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];
  }
  cache_->commit(slots, keep, s_);
}

void Engine::reset(int slot) {
  if (slot < 0 || slot >= c_.slots) qlog::fail("reset", "slot %d", slot);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  cache_->reset(slot, s_);
  hist_[slot] = 0, hold_pos_[slot] = -1;
  drop_mrows(slot);
#if GLM53F_MTP
  if (mtp_) mtp_->reset(slot);
#endif
  if (dfl_) dfl_->reset(slot);
  if (both_) pend_drop(slot), dfl_end_[slot] = dfl_gap_[slot] = 0, dby_[slot] = -1;
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int slot, long n) {
  if (slot < 0 || slot >= c_.slots || n < 0 || n > c_.ctx) qlog::fail("history", "slot %d at %ld", slot, n);
  if (cache_->rec_pending(k_kda_, slot)) flush_kda({slot});
  hist_[slot] = n, hold_pos_[slot] = -1;
  drop_mrows(slot);
  if (both_) {  // P3301: the block drafter's context — rows from n on are rewritten as they are committed again; a
                // jump forward leaves rows it never got (its window is whole again 2,047 positions on)
    pend_flush(slot);
    if (n > dfl_end_[slot]) dfl_gap_[slot] = n;
    dfl_end_[slot] = n, dby_[slot] = -1;
  }
}

void Engine::drop_mrows(int slot) {
  for (MtpRows& m : mrows_)
    if (m.slot == slot) m.n = 0, m.next.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool copy) {
    vcopy_ = copy;  // (P3302: a copy round is not a drafter's round)
    return step(ids, pos, sl, ss, true, {}, false, true);
  };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>& n,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    mrows_.assign(q.size(), MtpRows{});
    for (size_t b = 0; b < q.size(); b++) {
      sl[b] = q[b]->slot;
      MtpRows& r = mrows_[b];  // the kept rows: row = the sequence's first verify row (ss_ of the verify step)
      r.slot = sl[b], r.pos0 = p0[b], r.n = keep[b], r.row = ss_.at(b);
      for (int j = 1; j < keep[b]; j++) r.next.push_back(ids_.at(ss_[b] + j));
      (void)n;
    }
    mrows_open_ = true;  // (until draft() takes them, or the next step feeds them)
    commit(sl, keep);
    if (both_) commit_both(q, n, keep);  // P3302: the chooser's round
  };
  t.draft = [this](const std::vector<SpecSeq*>& q) {
    if (both_ && spec) return draft_both(q);  // P3301: each sequence by its drafter
    if (dfl_ && active_ == kDraftDflash && spec) {
      std::vector<DflRows> rws;
      for (const MtpRows& m : mrows_) rws.push_back(DflRows{m.slot, m.pos0, m.n, m.row});
      dfl_->draft(q, aux_, rws, *spec, dfl_opt());
      mrows_open_ = false;
      return;
    }
#if GLM53F_MTP
    if (mtp_ && spec) {
      for (const MtpRows& m : mrows_)
        if (m.n == 0) hold_pos_[m.slot] = -1;  // (the drafter's held row is the source)
      mtp_->draft(q, HN_, kHidden, mrows_, *spec);
      mrows_open_ = false;
      return;
    }
#endif
    if (draft) draft(q);
  };
  return t;
}

void Engine::draft_held(const std::vector<SpecSeq*>& q) {
  mrows_.assign(q.size(), MtpRows{});
  mrows_open_ = false;
  for (size_t b = 0; b < q.size(); b++) mrows_[b].slot = q[b]->slot, mrows_[b].pos0 = q[b]->pos, mrows_[b].n = 0;
  if (both_ && spec) return draft_both(q);  // P3301 (an MTP sequence's held row becomes its source there)
  for (size_t b = 0; b < q.size(); b++) hold_pos_[q[b]->slot] = -1;  // (the drafter's held row is its source now)
  if (dfl_ && active_ == kDraftDflash && spec) {  // (the prompt's rows are in its context already)
    std::vector<DflRows> rws(q.size());
    for (size_t b = 0; b < q.size(); b++) rws[b] = DflRows{q[b]->slot, q[b]->pos, 0, 0};
    dfl_->draft(q, aux_, rws, *spec, dfl_opt());
    return;
  }
#if GLM53F_MTP
  if (mtp_ && spec) {
    mtp_->draft(q, HN_, kHidden, mrows_, *spec);
    return;
  }
#endif
  if (draft) draft(q);
}

void Engine::use_drafter(int d) {
  if ((d == kDraftMtp && !mtp_) || (d == kDraftDflash && !dfl_) || (d != kDraftMtp && d != kDraftDflash))
    qlog::fail("model", "use_drafter %d: not made at init (drafter %d)", d, c_.drafter);
  active_ = d;
}

bool Engine::ckpt_save(int slot, int id) {
  if (both_) {  // P3301: the block drafter's ring is saved with the slot — its rows kept aside go in first
    pend_flush(slot);
    ckpt_gap_[id] = dfl_gap_.at(slot);
  }
  return cache_->ckpt_save(slot, id, hist_.at(slot), s_);
}
long Engine::ckpt_restore(int slot, int id) {
  const long q = cache_->ckpt_restore(slot, id, hist_.at(slot), s_);
  if (q < 0) return q;
  hist_[slot] = q, hold_pos_[slot] = -1;
  drop_mrows(slot);
  if (both_) pend_drop(slot), dfl_end_[slot] = q, dfl_gap_[slot] = std::min(q, ckpt_gap_[id]), dby_[slot] = -1;
#if GLM53F_MTP
  if (mtp_) mtp_->rewind(slot, q);
#endif
  return q;
}
long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (hist_.at(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, hist_[dst]);
  const long q = cache_->ckpt_share(dst, id, hist_.at(src), s_);
  if (q < 0) return q;
  hist_[dst] = q, hold_pos_[dst] = -1;
  drop_mrows(dst);
  if (both_) pend_drop(dst), dfl_end_[dst] = q, dfl_gap_[dst] = std::min(q, ckpt_gap_[id]), dby_[dst] = -1;
#if GLM53F_MTP
  if (mtp_) mtp_->reset(dst, q);  // (its rows below q are the holder's: the next feed continues at q, no gap)
#endif
  return q;
}

std::array<float, 2> Engine::mem_free_gib() { return both_ranks(*comm_, float(mem_free_local()), s_); }

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_) return 0;
  // each rank's room for the caches: its MemAvailable + the pool it holds now; the smaller one decides on both ranks (the
  // same numbers there), so both take the same chunk count whatever pool each started with
  const auto f = both_ranks(*comm_, float(mem_free_local() + double(cache_->total_chunks()) * 2 / 1024), s_);
  double gib = double(std::min(f[0], f[1])) - reserve_gib;
  if (max_gib > 0) gib = std::min(gib, max_gib);
  const size_t want = size_t(std::max(0.0, gib) * 512);
  if (!pool_->resize(std::max(want, cache_->total_chunks() - cache_->free_chunks())))
    qlog::warn("kv pool", "resize to %zu chunks refused", want);
  qlog::ok("kv pool", "rank %d · %zu chunks · %.1f GiB (MemAvailable + pool: rank0 %.1f, rank1 %.1f GiB; %.0f GiB kept free%s)",
           c_.rank, cache_->total_chunks(), double(cache_->total_chunks()) * 2 / 1024, f[0], f[1], reserve_gib,
           max_gib > 0 ? ", capped" : "");
  return cache_->total_chunks();
}

// ---- taps -----------------------------------------------------------------------------------------------------------
void Engine::tap(const char* name, int layer, const void* src, size_t row, std::vector<long> shape, int r0, int n,
                 cudaStream_t s) {
  const std::string k = layer >= 0 ? "L" + std::to_string(layer) + "." + name : std::string(name);
  Tap& t = taps_[k];
  if (t.row != row || t.cap < size_t(tap_rows_)) {
    if (t.d) CUDA_CHECK(cudaFree(t.d));
    t.cap = std::max<size_t>(tap_rows_, 64), t.row = row;
    CUDA_CHECK(cudaMalloc(&t.d, t.cap * row));
  }
  t.shape = shape;
  CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(t.d) + size_t(r0) * row, src, size_t(n) * row,
                             cudaMemcpyDeviceToDevice, s));
}

std::vector<std::pair<std::string, std::pair<const void*, std::vector<long>>>> Engine::taps() const {
  std::vector<std::pair<std::string, std::pair<const void*, std::vector<long>>>> v;
  for (const auto& [n, t] : taps_) {
    if (t.shape.empty()) continue;
    std::vector<long> sh{tap_rows_};
    sh.insert(sh.end(), t.shape.begin(), t.shape.end());
    v.push_back({n, {t.d, sh}});
  }
  return v;
}

// ---- vision hook (agent vision; model/vision.h) ----------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows, const bf16* emb) {
  if (rows.size() > size_t(c_.max_rows)) qlog::fail("step", "%zu given embedding rows > %d", rows.size(), c_.max_rows);
  if (!d_vrows_) CUDA_CHECK(cudaMalloc(&d_vrows_, size_t(c_.max_rows) * 4));  // 32 KiB, first use
  vrows_ = rows, nv_ = int(rows.size()), vemb_ = emb;
  if (nv_) CUDA_CHECK(cudaMemcpyAsync(d_vrows_, vrows_.data(), size_t(nv_) * 4, cudaMemcpyHostToDevice, s_));
}

void Engine::embed_given(const PCtx& c) {
  if (nv_) vis::vis_put_rows(b_->E, kHidden, d_vrows_, nv_, c.r0, c.n, vemb_, c.s);
}

}  // namespace glm53f
