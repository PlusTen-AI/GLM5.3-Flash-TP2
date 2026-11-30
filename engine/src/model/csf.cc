// csf.cc — csf_32x2_v1 NVFP4 scale planes → plain E4M3 [N, K/16] (see csf.h).
#include "model/csf.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

#include "core/log.h"

namespace glm53f {

namespace {
constexpr int kBR = 32, kBC = 2;      // a block: 32 rows × 2 columns
constexpr int kTR = 128, kTC = 4;     // a tile (native scale group): 128 rows × 4 columns
constexpr int kPage = 32;             // tiles a page
constexpr int kBits = 4;              // NVFP4: 4-bit codes
constexpr int kMaxBase = 256 - (1 << kBits);

std::string fmt(const char* f, long long a = 0, long long b = 0, long long c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}
}  // namespace

void csf_geometry(int rows, int cols, int64_t* blocks, int64_t* pages) {
  const int64_t groups = int64_t((rows + kTR - 1) / kTR) * ((cols + kTC - 1) / kTC);
  *blocks = int64_t(rows / kBR) * ((cols + kBC - 1) / kBC);
  *pages = (groups + kPage - 1) / kPage;
}

static std::string check_sizes(const CsfPlane& p) {
  if (p.rows <= 0 || p.rows % kBR || p.cols <= 0) return fmt("plane %lld × %lld: rows must be whole 32-row blocks", p.rows, p.cols);
  int64_t nb, np;
  csf_geometry(p.rows, p.cols, &nb, &np);
  if (p.n_bases != size_t(p.rows)) return fmt("bases %lld, want %lld", p.n_bases, p.rows);
  if (p.n_codes != size_t(int64_t(p.rows) * p.cols * kBits / 8)) return fmt("codes %lld, want %lld", p.n_codes, int64_t(p.rows) * p.cols / 2);
  if (p.n_page_bases != size_t(np)) return fmt("page_bases %lld, want %lld", p.n_page_bases, np);
  if (p.n_offsets != size_t(nb + np)) return fmt("offsets %lld, want %lld", p.n_offsets, nb + np);
  return "";
}

std::string csf_validate(const CsfPlane& p) {
  if (auto e = check_sizes(p); !e.empty()) return e;
  for (int r = 0; r < p.rows; r++)
    if (p.bases[r] > kMaxBase) return fmt("row %lld base %lld exceeds %lld", r, p.bases[r], kMaxBase);
  // walk the blocks in stored order: per page the prefixes start at 0 and never fall, a block's records are sorted,
  // unique, inside it; page_bases are 2 × the records before the page; the records cover the arena exactly
  int64_t block = 0, group = 0, total = 0;
  for (int tr = 0; tr < p.rows; tr += kTR) {
    const int nr = std::min(kTR, p.rows - tr);
    for (int tc = 0; tc < p.cols; tc += kTC, group++) {
      const int nc = std::min(kTC, p.cols - tc);
      const int64_t page = group / kPage;
      if (group % kPage == 0) {
        if (p.offsets[block + page] != 0) return fmt("page %lld: first prefix %lld, want 0", page, p.offsets[block + page]);
        if (p.page_bases[page] != uint64_t(2 * total)) return fmt("page %lld: base %lld, want %lld", page, p.page_bases[page], 2 * total);
      }
      for (int c = tc; c < tc + nc; c += kBC) {
        const int width = std::min(kBC, p.cols - c);
        for (int r = tr; r < tr + nr; r += kBR, block++) {
          const int64_t s = p.offsets[block + page], t = p.offsets[block + page + 1];
          if (t < s || t - s > kBR * width) return fmt("block %lld: %lld records", block, t - s);
          const int64_t o = p.page_bases[page] / 2;
          if (o + t > int64_t(p.n_exceptions)) return fmt("block %lld: records past the arena (%lld > %lld)", block, o + t, p.n_exceptions);
          int last = -1;
          for (int64_t i = o + s; i < o + t; i++) {
            const int pos = p.exceptions[i] & 255;
            if (pos >= 2 * kBR || pos % 2 >= width || pos <= last) return fmt("block %lld: record position %lld (after %lld)", block, pos, last);
            last = pos;
          }
          total += t - s;
        }
      }
    }
  }
  if (total != int64_t(p.n_exceptions)) return fmt("records %lld, arena %lld", total, p.n_exceptions);
  return "";
}

std::string csf_decode(const CsfPlane& p, uint8_t* dst, int r0, int r1, int c0, int c1) {
  if (auto e = check_sizes(p); !e.empty()) return e;
  if (!(0 <= r0 && r0 < r1 && r1 <= p.rows && 0 <= c0 && c0 < c1 && c1 <= p.cols))
    return fmt("rectangle rows [%lld, %lld) outside %lld rows (or empty columns)", r0, r1, p.rows);
  const int64_t ld = c1 - c0;
  size_t cursor = 0;
  int64_t block = 0, group = 0;
  uint8_t v[kBR][kBC];
  for (int tr = 0; tr < p.rows; tr += kTR) {
    const int nr = std::min(kTR, p.rows - tr);
    for (int tc = 0; tc < p.cols; tc += kTC, group++) {
      const int nc = std::min(kTC, p.cols - tc);
      if (tr >= r1 || tr + nr <= r0 || tc >= c1 || tc + nc <= c0) {  // outside: advance by geometry
        block += int64_t(nr / kBR) * ((nc + kBC - 1) / kBC);
        cursor += size_t(nr) * nc * kBits / 8;
        continue;
      }
      const int64_t page = group / kPage;
      if (page >= int64_t(p.n_page_bases)) return fmt("tile group %lld: page %lld past page_bases", group, page);
      const int64_t o = p.page_bases[page] / 2;
      for (int c = tc; c < tc + nc; c += kBC) {
        const int width = std::min(kBC, p.cols - c);
        const size_t size = size_t(kBR) * width * kBits / 8;
        for (int r = tr; r < tr + nr; r += kBR, block++, cursor += size) {
          if (r + kBR <= r0 || r >= r1 || c + width <= c0 || c >= c1) continue;  // block outside (tile partly in)
          if (cursor + size > p.n_codes) return fmt("block %lld: codes past the end", block);
          const uint8_t* cd = p.codes + cursor;
          for (int i = 0; i < kBR; i++) {
            const uint8_t base = p.bases[r + i];
            for (int j = 0; j < width; j++) {
              const int k = i * width + j;
              v[i][j] = uint8_t(base + ((cd[k >> 1] >> ((k & 1) * 4)) & 15));
            }
          }
          if (block + page + 1 >= int64_t(p.n_offsets)) return fmt("block %lld: past offsets", block);
          const int64_t s = p.offsets[block + page], t = p.offsets[block + page + 1];
          if (t < s || o + t > int64_t(p.n_exceptions)) return fmt("block %lld: records [%lld, %lld) out of the arena", block, o + s, o + t);
          for (int64_t x = o + s; x < o + t; x++) {
            const uint16_t rec = p.exceptions[x];
            const int pos = rec & 255;
            if (pos >= 2 * kBR || pos % 2 >= width) return fmt("block %lld: record position %lld", block, pos);
            v[pos >> 1][pos & 1] = uint8_t(rec >> 8);
          }
          const int i0 = std::max(r, r0) - r, i1 = std::min(r + kBR, r1) - r;
          const int j0 = std::max(c, c0) - c, j1 = std::min(c + width, c1) - c;
          for (int i = i0; i < i1; i++)
            for (int j = j0; j < j1; j++) dst[int64_t(r + i - r0) * ld + (c + j - c0)] = v[i][j];
        }
      }
    }
  }
  if (cursor != p.n_codes) return fmt("codes walked %lld of %lld", cursor, p.n_codes);
  return "";
}

size_t csf_bad_scales(const uint8_t* s, size_t n) {
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) bad += (s[i] & 0x80) || s[i] == 0x7F;
  return bad;
}

// ---- from the checkpoint ------------------------------------------------------------------------------------------
namespace {
struct Read {
  std::vector<uint8_t> c[5];
  CsfPlane p;
  uint64_t bytes = 0;
};
const char* kComp[5] = {"bases", "codes", "page_bases", "offsets", "exceptions"};

void read_plane(const Weights& W, const std::string& proj, Read* R) {
  const auto& w = W.info(proj + ".weight");
  if (w.shape.size() != 2 || w.dtype != "U8") qlog::fail("csf", "%s.weight: not a packed NVFP4 [N, K/2] tensor", proj.c_str());
  for (int i = 0; i < 5; i++) {
    const std::string n = proj + ".weight_scale.csf32_" + kComp[i];
    if (W.info(n).tp != "rep") qlog::fail("csf", "%s: tp %s, the loader reads csf planes whole (rep)", n.c_str(), W.info(n).tp.c_str());
    R->c[i] = W.raw(n);
    R->bytes += R->c[i].size();
  }
  CsfPlane& p = R->p;
  p.rows = int(w.shape[0]);
  p.cols = int(w.shape[1] * 2 / 16);
  p.bases = R->c[0].data(), p.n_bases = R->c[0].size();
  p.codes = R->c[1].data(), p.n_codes = R->c[1].size();
  p.page_bases = reinterpret_cast<const uint32_t*>(R->c[2].data()), p.n_page_bases = R->c[2].size() / 4;
  p.offsets = reinterpret_cast<const uint16_t*>(R->c[3].data()), p.n_offsets = R->c[3].size() / 2;
  p.exceptions = reinterpret_cast<const uint16_t*>(R->c[4].data()), p.n_exceptions = R->c[4].size() / 2;
}

// this rank's rectangle by the weight's split
void local_rect(const Weights& W, const std::string& proj, int rows, int cols, int* r0, int* r1, int* c0, int* c1) {
  const std::string& tp = W.info(proj + ".weight").tp;
  const int r = W.rank();
  *r0 = 0, *r1 = rows, *c0 = 0, *c1 = cols;
  if (tp == "d0") *r0 = r * rows / 2, *r1 = (r + 1) * rows / 2;
  else if (tp == "d1") *c0 = r * cols / 2, *c1 = (r + 1) * cols / 2;
  else if (tp != "rep") qlog::fail("csf", "%s.weight: tp %s (want d0, d1 or rep)", proj.c_str(), tp.c_str());
}
}  // namespace

void csf_local_shape(const Weights& W, const std::string& proj, int* rows, int* cols) {
  const auto& w = W.info(proj + ".weight");
  int r0, r1, c0, c1;
  local_rect(W, proj, int(w.shape[0]), int(w.shape[1] * 2 / 16), &r0, &r1, &c0, &c1);
  *rows = r1 - r0, *cols = c1 - c0;
}

static uint64_t load_one(const Weights& W, const std::string& proj, uint8_t* dst) {
  Read R;
  read_plane(W, proj, &R);
  if (auto e = csf_validate(R.p); !e.empty()) qlog::fail("csf", "%s: %s", proj.c_str(), e.c_str());
  int r0, r1, c0, c1;
  local_rect(W, proj, R.p.rows, R.p.cols, &r0, &r1, &c0, &c1);
  if (auto e = csf_decode(R.p, dst, r0, r1, c0, c1); !e.empty()) qlog::fail("csf", "%s: %s", proj.c_str(), e.c_str());
  if (size_t b = csf_bad_scales(dst, size_t(r1 - r0) * (c1 - c0)))
    qlog::fail("csf", "%s: %zu scale bytes not finite non-negative E4M3", proj.c_str(), b);
  return R.bytes;
}

void csf_load(const Weights& W, const std::string& proj, uint8_t* dst) { load_one(W, proj, dst); }

uint64_t csf_load_many(const Weights& W, const std::vector<CsfJob>& jobs) {
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> bytes{0};
  auto work = [&] {
    for (size_t i; (i = next.fetch_add(1)) < jobs.size();) bytes += load_one(W, jobs[i].proj, jobs[i].dst);
  };
  std::vector<std::thread> th;
  const int n = std::min<int>(load_threads(), int(jobs.size()));
  for (int t = 1; t < n; t++) th.emplace_back(work);
  work();
  for (auto& t : th) t.join();
  return bytes;
}

}  // namespace glm53f
