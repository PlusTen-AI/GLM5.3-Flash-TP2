// layer.cc — the GLM-5.3-Flash op table on core/program: per layer kind the kernel calls in the reference's order
// (docs/model.md; the eager plan is the forward), each with what it reads and writes, its row rule, the collective
// after it and the weights it reads. The derived plans (side streams P750, prefetch P350, graph parts P383, prefill
// lanes P260 + SP P261) move these calls only (core/program.h), so every one is bitwise the eager plan.
//
// Kinds: kda_dense (0–2) · kda_moe (4–42 but the DSA layers) · dsa_moe (3, 7, …, 43) · kda_moe_last (44: its FFN post is
// the head's). pre: embed + layer 0's attention pre. post: the head (last post + mean + final norm, lm_head).
// A lane (PCtx::lane ≥ 0) is a sub-step of one prefill sequence: its rows r0 … r0 + n − 1 at positions pos0 + r0 …;
// causal calls get the lane's sequence views (d_liseq_, d_lss_), row-wise calls only the row offset.
#include <cstring>

#include "core/log.h"
#include "kernels/dflash/dflash.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace glm53f {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  return o;
}
void gw(const GemmLin& L, std::vector<L2Range>& v) {
  if (!L.w) return;
  v.push_back(L2Range{L.w, size_t(L.npad) * L.k});
  const size_t sb = L.fmt == kGemmFp8b ? size_t(L.npad / 16) * (L.k / 128) * 4 : size_t(L.npad) * L.k / 32;
  v.push_back(L2Range{L.s, sb});
}
void lw(const Lin& L, std::vector<L2Range>& v) {
  if (L.pk && (!L.w || patch::on(patch::lin_pack12))) {  // P013 / P770: decode reads the 12-bit copy (768 B a tile and
    v.push_back(L2Range{L.pk, size_t(L.npad / 16) * (L.k / 32) * 768});  // k32 block)
    return;
  }
  if (L.w) v.push_back(L2Range{L.w, size_t(L.npad) * L.k * 2});
}
void mw(const mhc::MhcW& m, std::vector<L2Range>& v) {
  v.push_back(L2Range{m.fnq, size_t(mhc::kHidden) * mhc::kMix * 4 * 2});
}
std::function<bool(int)> pdl_on() { return [](int) { return true; }; }  // launched as programmatic dependents
std::function<bool(int)> pdl_lin() { return [](int M) { return M <= 32 && patch::on(patch::lin_pdl); }; }
// kernels launched as programmatic dependents by P380 dec_pdl (kernels/misc/p380_pdl.cuh: M ≤ 64) — the indexer's
std::function<bool(int)> pdl_380() { return [](int M) { return M <= 64 && patch::on(patch::dec_pdl); }; }
// the DSA q_a / kv_a norm pair: P4001 glue_pdl with P380
bool norm_pdl(int M) { return M <= 64 && patch::on(patch::dec_pdl) && patch::on(patch::glue_pdl); }
}  // namespace

void Engine::build_program() {
  Bufs& b = *b_;
  Program& p = prog_;
  const int H = kHidden;
  const long MR = c_.max_rows, LR = c_.logit_rows;
  // ---- buffers
  b.bE = p.buf("E", b.E, H * 2), b.bR = p.buf("R", b.R, 4L * H * 2), b.bX = p.buf("X", b.X, H * 2);
  b.bO = p.buf("O", b.O, H * 2), b.bPO = p.buf("PO", b.PO, 16), b.bCO = p.buf("CO", b.CO, 64);
  b.bQKV = p.buf("QKV", b.QKV, kKdaQKV * 2), b.bBT = p.buf("BT", b.BT, kKdaH * 2), b.bFA = p.buf("FA", b.FA, 256);
  b.bGA = p.buf("GA", b.GA, 256), b.bGF = p.buf("GF", b.GF, kKdaP * 2), b.bGZ = p.buf("GZ", b.GZ, kKdaP * 2);
  b.bCORE = p.buf("CORE", b.CORE, kKdaP * 2);
  b.bAQ = p.buf("AQ", b.AQ, 6144 + 192), b.bSQ = p.buf("SQ", b.SQ, 1024 + 32), b.bSH = p.buf("SH", b.SH, H * 2);
  b.bQKA = p.buf("QKA", b.QKA, 2048 * 2), b.bQC = p.buf("QC", b.QC, 1536 * 2), b.bKVN = p.buf("KVN", b.KVN, 512 * 2);
  b.bQB = p.buf("QB", b.QB, 16384 * 2), b.bQI = p.buf("QI", b.QI, 4096 * 2), b.bKR = p.buf("KR", b.KR, 256);
  b.bIG = p.buf("IG", b.IG, 256), b.bIW = p.buf("IW", b.IW, 128), b.bWQ = p.buf("WQ", b.WQ, 128);
  b.bQ8 = p.buf("Q8", b.Q8, 4096), b.bCAND = p.buf("CAND", b.CAND, kIdxList * 8);
  b.bCAND2 = p.buf("CAND2", b.CAND2, 2 * kIdxList * 8), b.bIDX = p.buf("IDX", b.IDX, kIdxLd * 4 + 16);
  b.bQLAT = p.buf("QLAT", b.QLAT, 32 * 512 * 2), b.bOLAT = p.buf("OLAT", b.OLAT, 32 * 512 * 2);
  b.bQX = p.buf("QX", b.QX, 64 * 512 * 2), b.bPART = p.buf("PART", b.PART, 64 * 512 * 2 + 64 * 4);
  b.bLX = p.buf("LX", b.LX, 64 * 4);
  b.bV = p.buf("V", b.V, 8192 * 2), b.bHN = p.buf("HN", b.HN, H * 2), b.bHEAD = p.buf("HEAD", b.HR, 0);
  b.bMLA = p.buf("mla", nullptr, 0, true, true), b.bIDXC = p.buf("idxc", nullptr, 0, true, true);
  b.bKDA = p.buf("kda", nullptr, 0, true, true);
  if (aux_) b_aux_ = p.buf("AUX", aux_, long(kDflAux) * H * 2);
  (void)MR, (void)LR;

  // ---- step-time views
  auto gk = [this] { return prefill_ ? kGemmPrefill : kGemmDec; };
  // P2015: a prefill chunk takes the absorbed q of all heads from q_b / kv_b whole (loaded when the patch was on)
  auto q_rep = [this] { return prefill_ && patch::on(patch::mla_q_rep) && L_[3]->qbf.w; };
  auto mk = [this] { return prefill_ ? mhc::Kind::prefill : mhc::Kind::dec; };
  struct SV {
    const IdxSeq* iseq;
    const int* ss;
    int B, maxpos;
  };
  auto sv = [this](const PCtx& c) {
    if (c.lane >= 0) return SV{d_liseq_ + c.lane, d_lss_ + 2 * c.lane, 1, lane_maxpos_.at(c.lane)};
    return SV{d_iseq_, d_ss_, B_, maxpos_};
  };
  auto W = [this](const PCtx& c) -> LayerW& { return *L_[c.layer]; };
  auto ws = [this](const PCtx& c) -> GemmWs& { return gws_[c.sid]; };
  auto gemm1 = [](int kind, const GemmLin& L, void* y, int ldy, const bf16* x, int ldx, int n, GemmWs& w,
                  cudaStream_t s) {
    const GemmOut o{&L, y, ldy, kEpiBf16};
    gemm(kind, o, GemmAct{x, ldx}, n, w, s);
  };
  // P1017 (kernels/gemm): prefill — dsa.o's FP8-block activation written by the V-space merge (gemm_act_quant's
  // bytes) in V's own rows, [e4m3 8192 | fp32 scales 64] in a row's 16 KiB (no bf16 V; V is read by dsa.o only), instead
  // of a bf16 V and a gemm_act_quant launch. Both ops check the switch in the same step: runtime toggles are exact.
  auto pq_dsa = [this] { return prefill_ && patch::on(patch::gemm_pq_dsa); };
  auto vq_act = [](bf16* v, int r0) {
    GemmAct a{};
    uint8_t* row = reinterpret_cast<uint8_t*>(v + size_t(r0) * 8192);
    a.q = row, a.qs = row + 8192, a.ldq = 8192 * 2, a.ldqs = 8192 * 2 / 4;
    return a;
  };

  // ---- the attention-side taps at a layer's start, the FFN side's after its mixer
  auto tap_in = [this](const PCtx& c, const char* side) {
    if (!tapping(c)) return;
    Bufs& b = *b_;
    const std::string s(side);
    tap((s + ".res").c_str(), c.layer, b.R + size_t(c.r0) * 4 * kHidden, 4 * kHidden * 2, {4, kHidden}, c.r0, c.n, c.s);
    tap((s + ".in").c_str(), c.layer, b.X + size_t(c.r0) * kHidden, kHidden * 2, {kHidden}, c.r0, c.n, c.s);
    tap((s + ".post").c_str(), c.layer, b.PO + size_t(c.r0) * 4, 16, {4}, c.r0, c.n, c.s);
    tap((s + ".comb").c_str(), c.layer, b.CO + size_t(c.r0) * 16, 64, {4, 4}, c.r0, c.n, c.s);
  };
  auto tap_out = [this](const PCtx& c, int layer, const char* name) {
    if (tapping(c)) tap(name, layer, b_->O + size_t(c.r0) * kHidden, kHidden * 2, {kHidden}, c.r0, c.n, c.s);
  };

  // ---- mHC boundaries
  auto mix_ffn = [&] {  // the attention's post + the FFN's pre (same layer)
    POp o = op("mhc.ffn", {b.bO, b.bR, b.bPO, b.bCO}, {b.bR, b.bPO, b.bCO, b.bX}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      tap_out(c, c.layer, "attn.out");
      // (the row-range entry: every pointer at the step's row 0, rows [r0, r0 + n) — SP halves and lanes bitwise per
      // row; the workspace rows absolute)
      mhc::post_pre_rows(W(c).mix_ffn, mhc::Step{b.O, b.R, b.PO, b.CO, b.X}, c.r0, c.n, mk(), c.s);
      tap_in(c, "ffn");
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { mw(L_[L]->mix_ffn, v); };
    o.pdl = pdl_on();
    return o;
  };
  auto mix_attn = [&] {  // the FFN's post + the next layer's attention pre
    POp o = op("mhc.attn", {b.bO, b.bR, b.bPO, b.bCO}, {b.bR, b.bPO, b.bCO, b.bX}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      tap_out(c, c.layer, "ffn.out");
      mhc::post_pre_rows(L_[c.layer + 1]->mix_attn, mhc::Step{b.O, b.R, b.PO, b.CO, b.X}, c.r0, c.n, mk(), c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { mw(L_[L + 1]->mix_attn, v); };
    o.pdl = pdl_on();
    return o;
  };

  // ---- KDA attention (34 layers)
  auto kda_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("kda.qkv", {b.bX}, {b.bQKV}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        tap_in(c, "attn");
        gemm1(gk(), W(c).qkv, b.QKV + size_t(c.r0) * kKdaQKV, kKdaQKV, b.X + size_t(c.r0) * H, H, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->qkv, v); };
      o.pdl = pdl_on(), o.own_first = true;
      v.push_back(o);
    }
    // the gate projections: b ‖ f_a ‖ g_a on x, then f_b ‖ g_b on f_a / g_a — each group one launch where a variant
    // covers it (lin_forward_parts: P671 decode, P670 prefill), else one call each (the base) — the same bits
    auto lin_ops = [&](const char* n, std::vector<int> rd, std::vector<int> wr, std::vector<Lin LayerW::*> ms,
                       std::vector<bf16*> in, std::vector<int> ldi, std::vector<bf16*> out, std::vector<int> ldo) {
      POp o = op(n, rd, wr, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        const int k = int(ms.size());
        const Lin* Ls[4];
        const bf16* xs[4];
        bf16* ys[4];
        for (int i = 0; i < k; i++)
          Ls[i] = &(W(c).*ms[i]), xs[i] = in[i] + size_t(c.r0) * ldi[i], ys[i] = out[i] + size_t(c.r0) * ldo[i];
        lin_forward_parts(Ls, xs, ys, k, c.n, c.s);
      };
      o.weights = [this, ms](int L, std::vector<L2Range>& v) {
        for (auto m : ms) lw(L_[L].get()->*m, v);
      };
      o.pdl = pdl_lin(), o.side = true, o.gate = patch::dec_sides, o.sp = false, o.own_first = true;
      return o;
    };
    v.push_back(lin_ops("kda.bfg", {b.bX}, {b.bBT, b.bFA, b.bGA}, {&LayerW::b, &LayerW::fa, &LayerW::ga},
                        {b.X, b.X, b.X}, {H, H, H}, {b.BT, b.FA, b.GA}, {kKdaH, 128, 128}));
    v.push_back(lin_ops("kda.fgb", {b.bFA, b.bGA}, {b.bGF, b.bGZ}, {&LayerW::fb, &LayerW::gb}, {b.FA, b.GA},
                        {128, 128}, {b.GF, b.GZ}, {kKdaP, kKdaP}));
    {
      POp o = op("kda.core", {b.bQKV, b.bBT, b.bGF, b.bGZ, b.bKDA}, {b.bCORE, b.bKDA}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        const int li = kda_index(c.layer), S = c_.slots;
        const KdaIn in{b.QKV + size_t(c.r0) * kKdaQKV, kKdaQKV, b.BT + size_t(c.r0) * kKdaH, kKdaH,
                       b.GF + size_t(c.r0) * kKdaP,   kKdaP,   b.GZ + size_t(c.r0) * kKdaP, kKdaP};
        bf16* core = b.CORE + size_t(c.r0) * kKdaP;
        KdaState* const* st = d_kst_ + size_t(li) * S;
        if (verify_) {
          KdaRec* const* rc = d_krec_ + size_t(li) * S;
          kda_verify(W(c).kda, in, core, st, rc, rc, d_npend_, q.ss, q.B, c.n, c.s);
        } else {
          kda_forward(prefill_ ? KdaKind::prefill : KdaKind::dec, W(c).kda, in, core, st, q.ss, q.B, c.n, c.s);
        }
      };
      o.pdl = pdl_on();
      v.push_back(o);
    }
    {
      POp o = op("kda.o", {b.bCORE}, {b.bO}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        gemm1(gk(), W(c).o, b.O + size_t(c.r0) * H, H, b.CORE + size_t(c.r0) * kKdaP, kKdaP, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->o, v); };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bO, o.coll.window = 0;
      v.push_back(o);
    }
  };

  // ---- DSA attention (11 layers)
  auto dsa_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("dsa.qkva", {b.bX}, {b.bQKA}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        tap_in(c, "attn");
        gemm1(gk(), W(c).qkva, b.QKA + size_t(c.r0) * 2048, 2048, b.X + size_t(c.r0) * H, H, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->qkva, v); };
      o.pdl = pdl_on();
      v.push_back(o);
    }
    {
      POp o = op("dsa.norm", {b.bQKA}, {b.bQC, b.bKVN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        rms_pair(b.QKA + size_t(c.r0) * 2048, 2048, c.n, 1536, W(c).qa_norm, b.QC + size_t(c.r0) * 1536, 1536, 512,
                 W(c).kva_norm, b.KVN + size_t(c.r0) * 512, 512, kNormEps, c.s, norm_pdl(c.n));
      };
      o.pdl = [](int M) { return norm_pdl(M); };
      v.push_back(o);
    }
    // the absorbed q of all 64 heads (the position-split attention): own heads + an all-gather of q_lat (decode
    // kind), or q_b and kv_b whole (P2015, prefill chunks) — the same chain per head (kernels/mla): same bits
    {
      POp o = op("dsa.qb", {b.bQC}, {b.bQB}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const GemmLin& q = q_rep() ? W(c).qbf : W(c).qb;
        gemm1(gk(), q, b.QB + size_t(c.r0) * 16384, 16384, b.QC + size_t(c.r0) * 1536, 1536, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->qb, v); };
      o.pdl = pdl_on(), o.own_first = true;
      v.push_back(o);
    }
    {
      POp o = op("mla.absorb", {b.bQB}, {b.bQLAT, b.bQX}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const MlaKind k = prefill_ ? kMlaPrefill : kMlaDec;
        if (q_rep())
          mla_absorb(b.QB + size_t(c.r0) * 16384, 16384, W(c).kvbf, kMlaAllHeads, c.n, b.QX + size_t(c.r0) * 64 * 512, k,
                     c.s);
        else
          mla_absorb(b.QB + size_t(c.r0) * 16384, 16384, W(c).kvb, kMlaHeads, c.n, b.QLAT + size_t(c.r0) * 32 * 512, k,
                     c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { v.push_back(L2Range{L_[L]->kvb, size_t(16384) * 512 * 2}); };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bQLAT}, o.coll.writes = {b.bQX}, o.coll.window = 2;
      o.coll.on = [] { return !patch::on(patch::dsa_gather1); };  // (P4000: idx.sel's gather carries it)
      o.coll.custom = [this, q_rep](const PCtx& c, PComm& pc, bool async) {  // own heads → QX [rank 0 | rank 1 heads]
        if (q_rep() || patch::on(patch::dsa_gather1)) return -1;
        Bufs& b = *b_;
        const long h = 32L * 512 * 2;
        const AgPiece pp{b.QLAT + size_t(c.r0) * 32 * 512, b.QX + size_t(c.r0) * 64 * 512, h, 2 * h, 0, h, int(h)};
        return pc.gather_rows(&pp, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    auto side = [](POp o) {
      o.side = true, o.gate = patch::dec_sides;
      return o;
    };
    // the query side (wq_b, then the head weights from x) and the key side (wk ‖ gate) as two ops, each with one
    // consumer side op (idx.q / idx.pool: P672 chains them on one side stream)
    {
      POp o = op("idx.wq", {b.bQC, b.bX}, {b.bQI, b.bIW}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(W(c).iwq, b.QC + size_t(c.r0) * 1536, b.QI + size_t(c.r0) * 4096, c.n, c.s);
        idx_weights(b.X + size_t(c.r0) * H, c.n, W(c).idx, b.IW + size_t(c.r0) * 32, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        lw(L_[L]->iwq, v);
        v.push_back(L2Range{L_[L]->idx.wp, size_t(32) * 4096 * 2});
      };
      o.pdl = pdl_lin();
      v.push_back(side(o));
    }
    {
      POp o = op("idx.wk", {b.bX}, {b.bKR, b.bIG}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const bf16* x = b.X + size_t(c.r0) * H;
        const Lin* Ls[2] = {&W(c).iwk, &W(c).igate};  // wk ‖ gate: one launch where a variant covers it (same bits)
        const bf16* xs[2] = {x, x};
        bf16* ys[2] = {b.KR + size_t(c.r0) * 128, b.IG + size_t(c.r0) * 128};
        lin_forward_parts(Ls, xs, ys, 2, c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(L_[L]->iwk, v), lw(L_[L]->igate, v); };
      o.pdl = pdl_lin();
      v.push_back(side(o));
    }
    {
      POp o = op("idx.q", {b.bQI, b.bIW}, {b.bQ8, b.bWQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        idx_query(b.QI + size_t(c.r0) * 4096, b.IW + size_t(c.r0) * 32, c.n, b.Q8 + size_t(c.r0) * 4096,
                  b.WQ + size_t(c.r0) * 32, c.s);
      };
      o.pdl = pdl_380();
      v.push_back(side(o));
    }
    {
      POp o = op("idx.pool", {b.bKR, b.bIG, b.bIDXC}, {b.bIDXC}, Rows::kRep);
      o.causal = true, o.sp = false;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        idx_kpool(b.KR + size_t(c.r0) * 128, b.IG + size_t(c.r0) * 128, q.iseq, q.B, c.n, W(c).idx,
                  idx_cache(dsa_index(c.layer)), c.s);
      };
      o.pdl = pdl_380();
      v.push_back(side(o));
    }
    {
      POp o = op("mla.store", {b.bKVN}, {b.bMLA}, Rows::kRep);
      o.sp = false;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        mla_kv_store(b.KVN + size_t(c.r0) * 512, 512, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                     mla_cache(dsa_index(c.layer)), c.s);
      };
      o.pdl = pdl_on();  // (kernels/mla launches it as a programmatic dependent)
      v.push_back(side(o));
    }
    {
      POp o = op("idx.sel", {b.bQ8, b.bWQ, b.bIDXC}, {b.bCAND}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        idx_select(b.Q8 + size_t(c.r0) * 4096, b.WQ + size_t(c.r0) * 32, q.iseq, q.B, c.n, q.maxpos, prefill_,
                   idx_cache(dsa_index(c.layer)), b.CAND + size_t(c.r0) * kIdxList, idx_ws_, idx_ws_bytes_, c.s);
      };
      o.pdl = pdl_380();
      // P4000 dsa_gather1: mla.absorb's own heads of q_lat (decode kind) as this gather's second piece — one collective
      // a DSA layer instead of two (the same bytes in the same places)
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bCAND, b.bQLAT}, o.coll.writes = {b.bCAND2, b.bQX};
      o.coll.window = 2;
      o.coll.pieces = [this, q_rep](const PCtx& c, AgPiece* pc) {  // [2][n][512] at the lane's rows 2·r0
        Bufs& b = *b_;
        const long row = kIdxList * sizeof(IdxCand);
        pc[0] = AgPiece{b.CAND + size_t(c.r0) * kIdxList, b.CAND2 + size_t(2) * c.r0 * kIdxList, row, row, 0,
                        (long long)c.n * row, int(row)};
        if (q_rep() || !patch::on(patch::dsa_gather1)) return 1;
        const long h = 32L * 512 * 2;  // own heads → QX [rank 0 | rank 1 heads], as mla.absorb's gather
        pc[1] = AgPiece{b.QLAT + size_t(c.r0) * 32 * 512, b.QX + size_t(c.r0) * 64 * 512, h, 2 * h, 0, h, int(h)};
        return 2;
      };
      v.push_back(o);
    }
    {
      POp o = op("idx.merge", {b.bCAND2}, {b.bIDX}, Rows::kRep);
      o.sp = false;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        idx_merge(b.CAND2 + size_t(2) * c.r0 * kIdxList, 2, q.iseq, q.B, c.n, b.IDX + size_t(c.r0) * kIdxLd,
                  b.CNT + c.r0, c.s);
        if (tapping(c)) tap("idx.cnt", c.layer, b.CNT + c.r0, 4, {1}, c.r0, c.n, c.s);
      };
      o.pdl = pdl_380();
      v.push_back(o);
    }
    // the attention of all 64 heads over the selected tokens this rank owns → partial (o / l bf16, lse); the peer's
    // 32 heads' half goes to it (an all-gather of half pieces: each rank sends only what the peer merges) → the exact
    // merge of this rank's 32 heads. Decode / verify exchange the latent partials (32 KiB a row) and merge before W_UV;
    // prefill chunks merge in V space (kernels/mla mla_vup_heads + mla_merge_v): W_UV of all 64 heads (kv_b whole) on
    // this rank's partial first, then the exchange of the peer's 32 heads (16 KiB a row) and the merge into V
    {
      POp o = op("mla.attn", {b.bQX, b.bIDX, b.bMLA}, {b.bPART}, Rows::kHeads);
      // (not `causal`: earlier rows reach it only through the latent cache, a whole buffer written on main — a causal
      // read of QX would make lane k + 1 wait for lane k's exchange, which writes QX rows of lane k)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        MlaOut out;
        out.part = b.PART + size_t(c.r0) * 64 * 512, out.part_bf16 = true, out.lse = b.LSE + size_t(c.r0) * 64;
        mla_attn(b.QX + size_t(c.r0) * 64 * 512, kMlaAllHeads, b.IDX + size_t(c.r0) * kIdxLd, kIdxLd, b.CNT + c.r0,
                 d_rslot_ + c.r0, c.n, mla_cache(dsa_index(c.layer)), out, mla_ws_, prefill_ ? kMlaPrefill : kMlaDec,
                 c.s);
      };
      o.pdl = pdl_on();
      v.push_back(o);
    }
    {
      // prefill: OLAT [n][64 × 256] = this rank's partial through W_UV of all 64 heads; decode: no launch. The
      // exchange after it: prefill the peer's 32 heads of OLAT (16 KiB a row), decode those of PART (32 KiB) → QX
      // ([rank] halves of the row), and the peer's lse → LX
      POp o = op("mla.vuph", {b.bPART}, {b.bOLAT}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!prefill_) return;
        Bufs& b = *b_;
        mla_vup_heads(b.PART + size_t(c.r0) * 64 * 512, kMlaAllHeads, W(c).kvbf, c.n, b.OLAT + size_t(c.r0) * 64 * 256,
                      64L * 256, kMlaPrefill, c.s);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bPART, b.bOLAT}, o.coll.writes = {b.bQX, b.bLX}, o.coll.window = 2;
      o.coll.pieces = [this](const PCtx& c, AgPiece* pc) {  // the peer's heads of this rank's partial → QX / LX [rank]
        Bufs& b = *b_;
        const int pr = 1 - c.rank;
        if (prefill_) {
          const long h = 32L * 256 * 2;
          pc[0] = AgPiece{b.OLAT + size_t(c.r0) * 64 * 256 + size_t(pr) * 32 * 256, b.QX + size_t(c.r0) * 64 * 512,
                          2 * h, 4 * h, 0, h, int(h)};
        } else {
          const long h = 32L * 512 * 2;
          pc[0] = AgPiece{b.PART + size_t(c.r0) * 64 * 512 + size_t(pr) * 32 * 512, b.QX + size_t(c.r0) * 64 * 512,
                          2 * h, 2 * h, 0, h, int(h)};
        }
        pc[1] = AgPiece{b.LSE + size_t(c.r0) * 64 + pr * 32, b.LX + size_t(c.r0) * 64, 256, 256, 0, 128, 128};
        return 2;
      };
      v.push_back(o);
    }
    {
      POp o = op("mla.merge", {b.bPART, b.bOLAT, b.bQX, b.bLX}, {b.bOLAT, b.bV}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const int r = c.rank;
        const float* lown = b.LSE + size_t(c.r0) * 64 + r * 32;
        const float* lpeer = b.LX + size_t(c.r0) * 64 + (1 - r) * 32;
        if (prefill_) {  // V space: own heads of OLAT (row 64 × 256), the peer's in QX (row 64 × 512, [rank] halves)
          const bf16* own = b.OLAT + size_t(c.r0) * 64 * 256 + size_t(r) * 32 * 256;
          const bf16* peer = b.QX + size_t(c.r0) * 64 * 512 + size_t(1 - r) * 32 * 256;
          const long lo = 64L * 256, lp = 64L * 512;
          if (pq_dsa()) {  // P1017: V's rows as dsa.o's quantized activation (no bf16 V)
            const GemmAct q = vq_act(b.V, c.r0);
            mla_merge_v(r ? peer : own, r ? lpeer : lown, r ? own : peer, r ? lown : lpeer, r ? lp : lo, r ? lo : lp, 64,
                        c.n, nullptr, 0, c.s, const_cast<uint8_t*>(q.q), static_cast<float*>(const_cast<void*>(q.qs)),
                        q.ldq, q.ldqs);
            return;
          }
          mla_merge_v(r ? peer : own, r ? lpeer : lown, r ? own : peer, r ? lown : lpeer, r ? lp : lo, r ? lo : lp, 64,
                      c.n, b.V + size_t(c.r0) * 8192, 8192, c.s);
          return;
        }
        const bf16* own = b.PART + size_t(c.r0) * 64 * 512 + size_t(r) * 32 * 512;
        const bf16* peer = b.QX + size_t(c.r0) * 64 * 512 + size_t(1 - r) * 32 * 512;
        mla_merge(r ? peer : own, r ? lpeer : lown, r ? own : peer, r ? lown : lpeer, 64L * 512, 64, true, c.n,
                  b.OLAT + size_t(c.r0) * 32 * 512, nullptr, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("mla.vup", {b.bOLAT}, {b.bV}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (prefill_) return;  // (prefill: merged in V space)
        Bufs& b = *b_;
        mla_vup(b.OLAT + size_t(c.r0) * 32 * 512, W(c).kvb, c.n, b.V + size_t(c.r0) * 8192, 8192, kMlaDec, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        v.push_back(L2Range{L_[L]->kvb, size_t(16384) * 512 * 2});
      };
      o.pdl = pdl_on();
      v.push_back(o);
    }
    {
      POp o = op("dsa.o", {b.bV}, {b.bO}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (pq_dsa())  // P1017: V quantized by mla.merge
          gemm(gk(), GemmOut{&W(c).dso, b.O + size_t(c.r0) * H, H, kEpiBf16}, vq_act(b.V, c.r0), c.n, ws(c), c.s);
        else
          gemm1(gk(), W(c).dso, b.O + size_t(c.r0) * H, H, b.V + size_t(c.r0) * 8192, 8192, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->dso, v); };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bO, o.coll.window = 0;
      v.push_back(o);
    }
  };

  // ---- FFN
  auto dense_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("dense.gu", {b.bX}, {b.bAQ}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        GemmOut out{&W(c).gu, nullptr, 0, kEpiGluQ};
        out.q = b.AQ + size_t(c.r0) * 6144, out.qs = b.AQS + size_t(c.r0) * 192, out.ldq = 6144;
        gemm(gk(), out, GemmAct{b.X + size_t(c.r0) * H, H}, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->gu, v); };
      o.pdl = pdl_on(), o.own_first = true;
      v.push_back(o);
    }
    {
      POp o = op("dense.down", {b.bAQ}, {b.bO}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        GemmAct a{};
        a.q = b.AQ + size_t(c.r0) * 6144, a.qs = b.AQS + size_t(c.r0) * 192, a.ldq = 6144;
        gemm(gk(), GemmOut{&W(c).down, b.O + size_t(c.r0) * H, H, kEpiBf16}, a, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->down, v); };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bO, o.coll.window = 1;
      v.push_back(o);
    }
  };
  // P2609 moe_route_first (decode kind): the MoE's routing — router, top-8, plan (kernels/moe moe_route) — before the
  // shared expert instead of at the head of the experts' launch: its latency chain runs while the shared expert's
  // weights stream, and the experts' launch (moe_experts) streams from its entry. The same items on the same
  // operands: same bits
  auto route_first = [this] { return !prefill_ && patch::on(patch::moe_route_first); };
  auto moe_ops = [&](std::vector<POp>& v) {
    {
      // (declared without reads / writes: its place on main — after mhc.ffn, before moe — is its only dependency, and
      // in a prefill step it does nothing; a declared read of X would move the lanes' SP gather join to it)
      POp o = op("moe.route", {}, {}, Rows::kRep);
      o.sp = false;
      o.run = [=](const PCtx& c) {
        if (!route_first()) return;
        Bufs& b = *b_;
        const bool t = tapping(c);
        moe::moe_route(W(c).experts, msc_, b.X + size_t(c.r0) * H, H, c.n, t ? b.IDS_T : nullptr, t ? b.WTS_T : nullptr,
                       c.s, a16_);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (patch::on(patch::moe_route_first)) v.push_back(L2Range{L_[L]->router, moe::kRouterBytes});
      };
      o.pdl = [](int) { return patch::on(patch::moe_route_first); };
      v.push_back(o);
    }
    {
      POp o = op("sh.gu", {b.bX}, {b.bSQ}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        GemmOut out{&W(c).gu, nullptr, 0, kEpiGluQ};
        out.q = b.SQ + size_t(c.r0) * 1024, out.qs = b.SQS + size_t(c.r0) * 32, out.ldq = 1024;
        gemm(gk(), out, GemmAct{b.X + size_t(c.r0) * H, H}, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->gu, v); };
      o.pdl = pdl_on(), o.own_first = true;
      v.push_back(o);
    }
    {
      POp o = op("sh.down", {b.bSQ}, {b.bSH}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        GemmAct a{};
        a.q = b.SQ + size_t(c.r0) * 1024, a.qs = b.SQS + size_t(c.r0) * 32, a.ldq = 1024;
        gemm(gk(), GemmOut{&W(c).down, b.SH + size_t(c.r0) * H, H, kEpiBf16}, a, c.n, ws(c), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { gw(L_[L]->down, v); };
      o.pdl = pdl_on();
      v.push_back(o);
    }
    {
      POp o = op("moe", {b.bX, b.bSH}, {b.bO}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const bool t = tapping(c);
        if (route_first())  // P2609: the routing ran before the shared expert (moe.route)
          moe::moe_experts(W(c).experts, msc_, c.n, b.O + size_t(c.r0) * H, H, b.SH + size_t(c.r0) * H, c.s, a16_);
        else  // P4004: rows that are not prompt rows W4A16 (kDecA16, also under prefill kernels: forced tokens)
          moe::moe_forward(W(c).experts, msc_, a16_ ? moe::kDecA16 : prefill_ ? moe::kPrefill : moe::kDec,
                           b.X + size_t(c.r0) * H, H, c.n, b.O + size_t(c.r0) * H, H, b.SH + size_t(c.r0) * H,
                           t ? b.IDS_T : nullptr, t ? b.WTS_T : nullptr, c.s);
        if (t) {
          tap("moe.ids", c.layer, b.IDS_T, 32, {8}, c.r0, c.n, c.s);
          tap("moe.w", c.layer, b.WTS_T, 32, {8}, c.r0, c.n, c.s);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (!patch::on(patch::moe_route_first)) v.push_back(L2Range{L_[L]->router, moe::kRouterBytes});
      };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bO, o.coll.window = 1;
      v.push_back(o);
    }
  };

  auto make = [&](bool dsa, bool dense, bool last) {
    std::vector<POp> v;
    if (dsa) dsa_ops(v);
    else kda_ops(v);
    v.push_back(mix_ffn());
    if (dense) dense_ops(v);
    else moe_ops(v);
    if (!last) v.push_back(mix_attn());
    return v;
  };
  const int k_kd = p.kind("kda_dense", make(false, true, false));
  const int k_km = p.kind("kda_moe", make(false, false, false));
  const int k_dm = p.kind("dsa_moe", make(true, false, false));
  const int k_kl = p.kind("kda_moe_last", make(false, false, true));
  // the DFlash2 drafter's aux rows (model/dflash.h): after layers 5 14 24 33 42 (KDA + MoE layers) the completed mHC
  // stream entering the next layer (R after mhc.attn), its mean over the 4 streams → AUX slot l (row-wise: SP-able)
  int k_ka = -1;
  if (aux_) {
    auto v = make(false, false, false);
    POp o = op("dfl.aux", {b.bR}, {b_aux_}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      dfl::aux_mean(b_->R + size_t(c.r0) * 4 * kHidden, c.n, dfl_aux_index(c.layer),
                    aux_ + size_t(c.r0) * kDflAux * kHidden, c.s);
    };
    v.push_back(o);
    k_ka = p.kind("kda_moe_aux", v);
  }
  std::vector<int> kinds(kLayers);
  for (int L = 0; L < kLayers; L++) {
    kinds[L] = L == kLayers - 1 ? k_kl : is_dsa(L) ? k_dm : is_dense(L) ? k_kd : k_km;
    if (k_ka >= 0 && dfl_aux_layer(L)) {
      if (kinds[L] != k_km) qlog::fail("model", "aux layer %d is not a KDA + MoE layer", L);
      kinds[L] = k_ka;
    }
  }
  if (is_dsa(kLayers - 1) || is_dense(kLayers - 1)) qlog::fail("model", "the last layer's kind");
  p.layers(kinds);

  // ---- pre: embed (vocab half + all-reduce) → layer 0's attention pre
  {
    std::vector<POp> pre;
    {
      POp o = op("embed", {}, {b.bE}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        embed_half(emb_, c.rank * kVocabHalf, kVocabHalf, H, d_ids_ + c.r0, c.n, b.E + size_t(c.r0) * H, c.s);
        embed_given(c);  // vision hook: given rows (image / video embeddings) instead of the token's
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bE, o.coll.window = 1;
      pre.push_back(o);
    }
    {
      POp o = op("mhc.embed", {b.bE}, {b.bR, b.bPO, b.bCO, b.bX}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("embed", -1, b.E + size_t(c.r0) * H, H * 2, {H}, c.r0, c.n, c.s);
        mhc::pre_embed_rows(L_[0]->mix_attn, mhc::Step{b.E, b.R, b.PO, b.CO, b.X}, c.r0, c.n, mk(), c.s);
      };
      o.weights = [this](int, std::vector<L2Range>& v) {
        v.push_back(L2Range{L_[0]->mix_attn.fnb, size_t(mhc::kHidden) * mhc::kMix * 4});
      };
      o.pdl = pdl_on();
      pre.push_back(o);
    }
    p.pre(std::move(pre));
  }
  // ---- post: the head
  {
    std::vector<POp> post;
    if (aux_) {  // the aux rows read whole after the step (the drafter): a non-SP reader, so prefill lanes + SP gather them
      POp o = op("dfl.aux_rows", {b_aux_}, {}, Rows::kRep);
      o.run = [](const PCtx&) {};
      o.sp = false;
      post.push_back(o);
    }
    {
      POp o = op("head.mhc", {b.bO, b.bR, b.bPO, b.bCO}, {b.bHN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        tap_out(c, kLayers - 1, "ffn.out");
        mhc::head_rows(mhc::Step{b.O, b.R, b.PO, b.CO, nullptr}, c.r0, c.n, nullptr, norm_w_, b.HN, c.s);
        if (tapping(c)) tap("final.norm", -1, b.HN + size_t(c.r0) * H, H * 2, {H}, c.r0, c.n, c.s);
      };
      o.pdl = pdl_on();
      post.push_back(o);
    }
    {
      POp o = op("head.lm", {b.bHN}, {b.bHEAD}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (R_ <= 0) return;
        gather_rows(b.HN, H * 2, d_lr_, R_, b.HR, H * 2, H * 2, c.s);
        gemm(kGemmDec, GemmOut{&lm_, b.LOGH, kVocabHalf, kEpiF32}, GemmAct{b.HR, H}, R_, gws_[0], c.s);
      };
      o.weights = [this](int, std::vector<L2Range>& v) { gw(lm_, v); };
      o.pdl = pdl_on();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bHEAD}, o.coll.writes = {b.bHEAD}, o.coll.window = 2;
      o.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
        Bufs& b = *b_;
        if (R_ <= 0) return -1;
        const long hw = long(kVocabHalf) * 4;
        const AgPiece pp{b.LOGH, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
        return pc.gather_rows(&pp, 1, R_, c.s, async);
      };
      post.push_back(o);
    }
    p.post(std::move(post));
  }
}

}  // namespace glm53f
