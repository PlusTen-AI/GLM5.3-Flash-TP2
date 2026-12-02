// csf.h — the routed experts' NVFP4 weight scales, stored as csf_32x2_v1 (lossless), decoded at load to plain E4M3
// per-16 block scales: one byte per 16 weights, row-major [N, K/16] — what the checkpoint would hold uncompressed
// (the MTP layer's experts hold exactly that, `weight_scale` F8_E4M3). Host code, no GPU.
//
// The format (b12x loader/_csf_blocks.py CsfBlockPlane, read by vLLM model_loader/csf_utils.py): one projection's
// scale plane [rows = N, cols = K/16] is five tensors `<proj>.weight_scale.csf32_<c>`:
//   bases [rows] u8               the row's palette base (≤ 240); a value = base + its 4-bit code, unless excepted
//   codes [rows·cols/2] u8        4-bit codes in 32×2 blocks (32 rows × 2 columns; a last odd column alone), row-major
//                                 inside a block, low nibble first. Visit order: 128-row × 4-column tiles row-major over
//                                 the plane; inside a tile its column pairs, inside a pair its 32-row blocks
//   page_bases [pages] u32        the byte offset (2 a record) of a page's first exception; a page = 32 tiles
//   offsets [blocks + pages] u16  a page's block prefixes, one terminal entry a page: the records of block b (page p)
//                                 are exceptions[page_bases[p]/2 + offsets[b+p] … page_bases[p]/2 + offsets[b+p+1])
//   exceptions [n] u16            (byte << 8) | (2·row + column) inside the block: the exact scale byte where
//                                 base + code misses; sorted and unique inside a block
// Checked bit for bit against the official decoder (vLLM tests/quantization/csf_fixtures.py decode_planes) on the
// checkpoint's own planes (layer 10 expert 0 gate / up / down: whole planes, both ranks' halves, odd rectangles;
// session 1). With P1200 the decoded scales are re-encoded at load into the compressed layout (kernels/expert/fmt_nvfp4_a4.cuh
// cs) — the kernels read them compressed; 72 checkpoint planes (layers 3 / 22 / 44): 0.29 % of the scales outside a
// row's 16-code window, 0.31 % of the super-chunks escaped whole.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/weights.h"

namespace glm53f {

// Views of one plane's five components (element counts, not bytes).
struct CsfPlane {
  int rows = 0, cols = 0;  // the logical scale plane [N, K/16]
  const uint8_t* bases = nullptr;
  size_t n_bases = 0;
  const uint8_t* codes = nullptr;
  size_t n_codes = 0;
  const uint32_t* page_bases = nullptr;
  size_t n_page_bases = 0;
  const uint16_t* offsets = nullptr;
  size_t n_offsets = 0;
  const uint16_t* exceptions = nullptr;
  size_t n_exceptions = 0;
};

// (blocks, pages) of a rows × cols plane.
void csf_geometry(int rows, int cols, int64_t* blocks, int64_t* pages);

// Every structural rule of the format (b12x CsfBlockPlane.validate): component sizes from the geometry, bases ≤ 240,
// offsets start each page at 0 and never fall, a block holds at most 32 × width records, page_bases = 2 × the running
// record count, the records cover the arena exactly, positions in the block and sorted. "" = valid, else the reason.
std::string csf_validate(const CsfPlane& p);

// Decode rows [r0, r1) × columns [c0, c1) (any rectangle) into dst, row-major [(r1 − r0), (c1 − c0)]. Tiles outside
// it are skipped by geometry (no reads). Index bounds are checked as it goes; csf_validate is the full set.
// "" = done, else the reason (dst then partly written).
std::string csf_decode(const CsfPlane& p, uint8_t* dst, int r0, int r1, int c0, int c1);
inline std::string csf_decode(const CsfPlane& p, uint8_t* dst) { return csf_decode(p, dst, 0, p.rows, 0, p.cols); }

// Bytes of an E4M3 scale array that are not a finite non-negative value (sign bit set or NaN 0x7F); 0 = clean.
size_t csf_bad_scales(const uint8_t* s, size_t n);

// ---- from the checkpoint ------------------------------------------------------------------------------------------
// This rank's E4M3 scales of one NVFP4-csf linear `proj` (e.g. "model.language_model.layers.3.mlp.experts.7.up_proj"):
// the five csf32 components read whole (tensor table tp rep), validated, and the rank's half decoded by the weight's
// split — `<proj>.weight` tp d0 (out: gate / up) → rows [r·N/2, (r+1)·N/2), d1 (in: down) → columns
// [r·C/2, (r+1)·C/2), rep → all. dst: local_rows × local_cols bytes (csf_local_shape). Fails (qlog) on a malformed
// plane or a scale byte that is not finite non-negative.
void csf_local_shape(const Weights& W, const std::string& proj, int* rows, int* cols);
void csf_load(const Weights& W, const std::string& proj, uint8_t* dst);
// Many at once on load_threads() threads (one projection a task). Returns the bytes read from the files.
struct CsfJob { std::string proj; uint8_t* dst; };
uint64_t csf_load_many(const Weights& W, const std::vector<CsfJob>& jobs);

}  // namespace glm53f
