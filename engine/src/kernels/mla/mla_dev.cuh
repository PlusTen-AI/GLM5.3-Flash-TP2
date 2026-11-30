// mla_dev.cuh — device helpers of the mla family (mla.cu): MMA / ldmatrix / cp.async / mbarrier / named barriers /
// PDL wrappers, base-2 exp, and the chunk fold (mla.h "Bits").
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

#include "core/common.h"

namespace glm53f {
namespace mla_dev {

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sm(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(sm(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(sm(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(sm(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(sm(p)));
}
// 16 B global → shared; ok false: 16 zero bytes (src not read)
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sm(smem)), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// mbarriers and named barriers
__device__ __forceinline__ void mb_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sm(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sm(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sm(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\n"
               "DONE:\n}\n" ::"r"(sm(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

// PDL: dependents may launch now; wait for the predecessors' completion (no-op without the launch attribute)
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

// L2 evict_last policy and a TMA bulk row copy (global → shared, completion on an mbarrier)
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
template <int BYTES>
__device__ __forceinline__ void bulk_row(void* dst, const void* src, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(sm(dst)), "l"(src), "n"(BYTES), "r"(sm(bar)), "l"(pol)
               : "memory");
}

// 2^x (b12x's ex2.approx.ftz): 2^−inf = +0
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// a / b correctly rounded without __fdiv_rn's slow-path subroutine (a CALL makes ptxas ignore setmaxnreg): the FFMA
// sequence of its fast path (rcp, one reciprocal refinement, two quotient corrections), whose result is IEEE RN for
// the operands it is taken with — the callers' b is normal in [2^-100, 2^100] and a finite; |a| < 2^-100 (o of a
// cancelling head, or 0) is scaled by 2^100 first (exact; the result scaled back exactly unless it is subnormal)
__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
  r = __fmaf_rn(__fmaf_rn(-b, r, 1.f), r, r);
  const bool tiny = fabsf(a) < 0x1p-100f;
  const float x = tiny ? __fmul_rn(a, 0x1p100f) : a;
  float q = __fmaf_rn(x, r, 0.f);
  q = __fmaf_rn(r, __fmaf_rn(-b, q, x), q);
  q = __fmaf_rn(r, __fmaf_rn(-b, q, x), q);
  return tiny ? __fmul_rn(q, 0x1p-100f) : q;
}

// fold of state A (mA, lA) with partial B (mB, lB), base 2: mode 0 o = oA·fa + oB·fb, 1 o = oB (A empty), 2 o = oA
// (B empty). No contraction (explicit _rn): every kernel computes the same bits.
struct Fold {
  float fa, fb;
  int mode;
};
__device__ __forceinline__ Fold fold_ml(float& mA, float& lA, float mB, float lB) {
  if (mB == -INFINITY) return {0.f, 0.f, 2};
  if (mA == -INFINITY) {
    mA = mB, lA = lB;
    return {0.f, 1.f, 1};
  }
  const float m = fmaxf(mA, mB);
  const float a = ex2(__fsub_rn(mA, m)), b = ex2(__fsub_rn(mB, m));
  lA = __fadd_rn(__fmul_rn(lA, a), __fmul_rn(lB, b));
  mA = m;
  return {a, b, 0};
}
__device__ __forceinline__ float fold_o(float oA, float oB, Fold f) {
  return f.mode == 0 ? __fadd_rn(__fmul_rn(oA, f.fa), __fmul_rn(oB, f.fb)) : f.mode == 1 ? oB : oA;
}

}  // namespace mla_dev
}  // namespace glm53f
