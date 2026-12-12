#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "models/qwen4exp/alchemist/capture.h"
#include "models/qwen4exp/alchemist/capture_host.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

void fill_cand(uint32_t *w, uint32_t first, uint32_t count) {
  std::memset(w, 0, CAP_CAND * 4);
  w[0] = count;
  for (uint32_t i = 0; i < count; i++) {
    w[2 + 2 * i] = first + 2 * i;
    w[3 + 2 * i] = fbits(0.5f + 0.001f * (float)i);
  }
}

void capture_case(ze::Runtime &rt, ze::Library &lib, uint32_t card, int &failures) {
  const uint32_t rows = 2, nq = 1, hp = 1, nkv = 1, embd = 8, hc_dim = 4, s_stride = 4, max_ctx = 16, npp = 8,
                 kv_cells = 32;
  const engine::alchemist::CaptureLayout lay = engine::alchemist::capture_layout(nq, hp, nkv, embd, hc_dim, s_stride, rows);
  auto *dump = static_cast<uint8_t *>(rt.alloc_host(lay.total));
  std::memset(dump, 0, lay.total);
  engine::alchemist::CapturePointers cp = engine::alchemist::capture_pointers(dump, lay);
  auto *hit = static_cast<uint32_t *>(rt.alloc_device(card, 8 * 4));
  auto *status = static_cast<uint32_t *>(rt.alloc_device(card, rows * 4 * 4));
  auto *part = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * embd * 2));
  auto *pex = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * embd * 2));
  auto *cells = static_cast<uint32_t *>(rt.alloc_host((size_t)rows * Q_IDX_CELLS * 4));
  auto *ncells = static_cast<uint32_t *>(rt.alloc_host(rows * 4));
  auto *cand0 = static_cast<uint32_t *>(rt.alloc_host((size_t)rows * CAP_CAND * 4));
  auto *cand1 = static_cast<uint32_t *>(rt.alloc_host((size_t)rows * CAP_CAND * 4));
  auto *qt = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * hp * Q_ATT_D * 2));
  auto *Q = static_cast<float *>(rt.alloc_host((size_t)rows * nq * 2 * Q_ATT_D * 4));
  auto *o16 = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * nq * Q_ATT_D * 2));
  auto *kh = static_cast<uint16_t *>(rt.alloc_host((size_t)max_ctx * nkv * Q_ATT_D * 2));
  auto *vh = static_cast<uint16_t *>(rt.alloc_host((size_t)max_ctx * nkv * Q_ATT_D * 2));
  auto *khost = static_cast<uint8_t *>(rt.alloc_host((size_t)kv_cells * nkv * KV_HEAD_BYTES));
  auto *vhost = static_cast<uint8_t *>(rt.alloc_host((size_t)kv_cells * nkv * KV_HEAD_BYTES));
  auto *ptab = static_cast<uint32_t *>(rt.alloc_host((size_t)npp * 4));
  auto *merged = static_cast<float *>(rt.alloc_host((size_t)rows * 2 * (Q_IDX_BLOCKS + 1) * 4));
  auto *blocks = static_cast<uint32_t *>(rt.alloc_host((size_t)rows * (Q_IDX_BLOCKS + 1) * 4));
  auto *bscores = static_cast<float *>(rt.alloc_host((size_t)rows * (Q_IDX_BLOCKS + 1) * 4));
  auto *R = static_cast<float *>(rt.alloc_host((size_t)rows * hc_dim * 4));
  auto *S = static_cast<float *>(rt.alloc_host((size_t)s_stride * 4));
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan) * PROMPT_MAX_RUNS));
  std::memset(runs, 0, sizeof(PromptPlan) * PROMPT_MAX_RUNS);
  runs[0] = {rows, 0, 0, 0};
  for (uint32_t i = 0; i < rows * embd; i++) part[i] = pex[i] = 0x3c00;
  part[1 * embd + 3] = 0x7e00;
  for (uint32_t r = 0; r < rows; r++) {
    if (r == 0) {
      cells[r * Q_IDX_CELLS + 0] = 0;
      ncells[r] = 1;
    } else {
      cells[r * Q_IDX_CELLS + 0] = 0;
      cells[r * Q_IDX_CELLS + 1] = 1;
      ncells[r] = 2;
    }
    fill_cand(cand0 + (size_t)r * CAP_CAND, 100, 5);
    fill_cand(cand1 + (size_t)r * CAP_CAND, 101, 5);
    for (uint32_t i = 0; i < hp * Q_ATT_D; i++) qt[(size_t)r * hp * Q_ATT_D + i] = (uint16_t)(0x3c00 + i % 4);
    for (uint32_t i = 0; i < nq * 2 * Q_ATT_D; i++) Q[(size_t)r * nq * 2 * Q_ATT_D + i] = 0.25f * (float)i;
    for (uint32_t i = 0; i < nq * Q_ATT_D; i++) o16[(size_t)r * nq * Q_ATT_D + i] = 0x3c00;
    for (uint32_t i = 0; i < 2 * (Q_IDX_BLOCKS + 1); i++) merged[(size_t)r * 2 * (Q_IDX_BLOCKS + 1) + i] = 1e30f;
    for (uint32_t i = 0; i < Q_IDX_BLOCKS + 1; i++) {
      blocks[(size_t)r * (Q_IDX_BLOCKS + 1) + i] = i;
      bscores[(size_t)r * (Q_IDX_BLOCKS + 1) + i] = 0.5f;
    }
    for (uint32_t i = 0; i < hc_dim; i++) R[(size_t)r * hc_dim + i] = 1.0f + (float)i;
  }
  for (uint32_t i = 0; i < max_ctx * nkv * Q_ATT_D; i++) kh[i] = vh[i] = 0x3c00;
  kh[(size_t)1 * nkv * Q_ATT_D + 7] = 0x7e00;
  std::memset(khost, 0, (size_t)kv_cells * nkv * KV_HEAD_BYTES);
  std::memset(vhost, 0, (size_t)kv_cells * nkv * KV_HEAD_BYTES);
  for (uint32_t i = 0; i < npp; i++) ptab[i] = i;
  for (uint32_t i = 0; i < s_stride; i++) S[i] = 2.0f;

  CaptureArgs a{};
  a.layer = 7;
  a.mixer = 0;
  a.rows = rows;
  a.max_ctx = max_ctx;
  a.max_end = rows;
  a.npp = npp;
  a.kv_cells = kv_cells;
  a.nq = nq;
  a.hp = hp;
  a.nkv = nkv;
  a.embd = embd;
  a.hc_dim = hc_dim;
  a.s_stride = s_stride;
  a.cand_stride = CAP_CAND;
  a.has_khost = 1;
  a.o16_stride = nq * Q_ATT_D;

  ze::List L(rt, card, ze::List::immediate);
  const uint32_t zero = 0, none = 0xffffffffu;
  L.fill(hit, &zero, 4, 8 * 4);
  L.fill(hit + 1, &none, 4, 3 * 4);
  L.fill(status, &zero, 4, rows * 4 * 4);
  L.launch(lib.get(card, "qwen4exp_capture", "capture_scan"), {part, embd, 0u, rows, hit, pex, 64u}, rows, 1, 1, 256);
  L.launch(lib.get(card, "qwen4exp_capture", "capture_dump"),
           {hit, cp.meta, status, cells, ncells, cand0, cand1, qt, Q, o16, o16, part, pex, kh, vh, khost, vhost, ptab,
            merged, blocks, bscores, R, S, runs, cp.cells, cp.status, cp.cand, cp.cand + CAP_CAND, cp.qt, cp.q,
            cp.o16, cp.o16_live, cp.part, cp.pex, cp.kh, cp.vh, cp.khost, cp.vhost, cp.ptab, cp.cellmap, cp.merged, cp.blocks,
            cp.bscores, cp.rrow, cp.srow, a},
           1, 1, 1, 1024);
  L.synchronize();
  auto *hit_h = static_cast<uint32_t *>(rt.alloc_host(8 * 4));
  L.copy(hit_h, hit, 8 * 4);
  L.synchronize();
  std::printf("  hit %08x %08x %08x %08x %08x; meta %08x trig %u row %u dim %u bits %04x nc %u nkv %u pos %u slot %u\n",
              hit_h[0], hit_h[1], hit_h[2], hit_h[3], hit_h[4], cp.meta->magic, cp.meta->trigger, cp.meta->row,
              cp.meta->dim, cp.meta->bits, cp.meta->ncells, cp.meta->nkv, cp.meta->pos0, cp.meta->slot);
  bool ok = cp.meta->magic == CAP_MAGIC && cp.meta->trigger == CAP_PARTIAL && cp.meta->layer == 7 &&
            cp.meta->mixer == 0 && cp.meta->row == 1 && cp.meta->dim == 3 && cp.meta->bits == 0x7e00 &&
            cp.meta->ncells == 2 && cp.meta->nkv == 2 && cp.meta->pos0 == 0 && cp.meta->slot == 0;
  ok = ok && cp.cells[0] == 0 && cp.cells[1] == 1 && cp.status[0] == 0;
  ok = ok && std::equal(cand0 + (size_t)1 * CAP_CAND, cand0 + (size_t)2 * CAP_CAND, cp.cand);
  ok = ok && std::equal(cand1 + (size_t)1 * CAP_CAND, cand1 + (size_t)2 * CAP_CAND, cp.cand + CAP_CAND);
  ok = ok && cp.qt[0] == qt[(size_t)1 * hp * Q_ATT_D] && cp.o16[0] == o16[(size_t)1 * nq * Q_ATT_D];
  ok = ok && cp.part[3] == 0x7e00 && cp.rrow[0] == R[(size_t)1 * hc_dim] && cp.srow[0] == 2.0f;
  ok = ok && cp.cellmap[0] == 0 && cp.cellmap[4] == 1;
  ok = ok && (cp.cellmap[4 * 1 + 3] & 1u) != 0 && (cp.cellmap[4 * 1 + 3] >> 8) == 7;
  ok = ok && cp.meta->kv_bad == 1 && cp.meta->cell_bad == 0;
  std::printf("capture partial: %s\n", ok ? "ok" : "FAIL");
  if (!ok) failures++;
  if (FILE *f = std::fopen("/tmp/alchemist-capture-selftest.bin", "wb")) {
    std::fwrite(dump, 1, lay.total, f);
    std::fclose(f);
  }

  std::memset(dump, 0, lay.total);
  cells[(size_t)1 * Q_IDX_CELLS + 0] = 999;
  ncells[1] = 1;
  L.fill(hit, &zero, 4, 8 * 4);
  L.fill(hit + 1, &none, 4, 3 * 4);
  L.launch(lib.get(card, "qwen4exp_capture", "capture_cells"), {cells, ncells, 0u, rows, runs, max_ctx, hit}, rows, 1,
           1, 256);
  L.launch(lib.get(card, "qwen4exp_capture", "capture_dump"),
           {hit, cp.meta, status, cells, ncells, cand0, cand1, qt, Q, o16, o16, part, pex, kh, vh, khost, vhost, ptab,
            merged, blocks, bscores, R, S, runs, cp.cells, cp.status, cp.cand, cp.cand + CAP_CAND, cp.qt, cp.q,
            cp.o16, cp.o16_live, cp.part, cp.pex, cp.kh, cp.vh, cp.khost, cp.vhost, cp.ptab, cp.cellmap, cp.merged, cp.blocks,
            cp.bscores, cp.rrow, cp.srow, a},
           1, 1, 1, 1024);
  L.synchronize();
  L.copy(hit_h, hit, 8 * 4);
  L.synchronize();
  std::printf("  cells hit %08x %08x %08x %08x %08x; meta %08x trig %u row %u dim %u nc %u nkv %u cellbad %u\n",
              hit_h[0], hit_h[1], hit_h[2], hit_h[3], hit_h[4], cp.meta->magic, cp.meta->trigger, cp.meta->row,
              cp.meta->dim, cp.meta->ncells, cp.meta->nkv, cp.meta->cell_bad);
  bool cok = cp.meta->magic == CAP_MAGIC && cp.meta->trigger == CAP_CELLS && cp.meta->row == 1 &&
             cp.meta->dim == 0 && cp.meta->ncells == 1 && cp.meta->nkv == 2 && cp.meta->cell_bad == 1;
  std::printf("capture cells: %s\n", cok ? "ok" : "FAIL");
  if (!cok) failures++;

  rt.free(dump);
  for (void *p : {(void *)hit, (void *)hit_h, (void *)status, (void *)part, (void *)pex, (void *)cells, (void *)ncells,
                  (void *)cand0, (void *)cand1, (void *)qt, (void *)Q, (void *)o16, (void *)kh, (void *)vh,
                  (void *)khost, (void *)vhost, (void *)ptab, (void *)merged, (void *)blocks, (void *)bscores,
                  (void *)R, (void *)S, (void *)runs})
    rt.free(p);
}

void merge_case(ze::Runtime &rt, ze::Library &lib, uint32_t card, int &failures) {
  const uint32_t n = 513;
  auto *c0 = static_cast<uint32_t *>(rt.alloc_host(CAP_CAND * 4));
  auto *c1 = static_cast<uint32_t *>(rt.alloc_host(CAP_CAND * 4));
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan) * PROMPT_MAX_RUNS));
  std::memset(runs, 0, sizeof(PromptPlan) * PROMPT_MAX_RUNS);
  auto *merged_u = static_cast<float *>(rt.alloc_host(2 * (Q_IDX_BLOCKS + 1) * 4));
  auto *merged_d = static_cast<float *>(rt.alloc_host(2 * (Q_IDX_BLOCKS + 1) * 4));
  auto *blocks_u = static_cast<uint32_t *>(rt.alloc_host((Q_IDX_BLOCKS + 1) * 4));
  auto *blocks_d = static_cast<uint32_t *>(rt.alloc_host((Q_IDX_BLOCKS + 1) * 4));
  auto *bs_u = static_cast<float *>(rt.alloc_host((Q_IDX_BLOCKS + 1) * 4));
  auto *bs_d = static_cast<float *>(rt.alloc_host((Q_IDX_BLOCKS + 1) * 4));
  auto *cells_u = static_cast<uint32_t *>(rt.alloc_host(Q_IDX_CELLS * 4));
  auto *cells_d = static_cast<uint32_t *>(rt.alloc_host(Q_IDX_CELLS * 4));
  auto *nc_u = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *nc_d = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *status = static_cast<uint32_t *>(rt.alloc_device(card, 4 * 4));
  auto *status_h = static_cast<uint32_t *>(rt.alloc_host(4 * 4));
  ze::List L(rt, card, ze::List::immediate);
  const uint32_t zero = 0;
  for (uint32_t pos0 : {15234u, 41257u, 100u}) {
    fill_cand(c0, 2500, n);
    fill_cand(c1, 2501, n);
    runs[0] = {1, pos0, 0, 0};
    for (uint32_t i = 0; i < 2 * (Q_IDX_BLOCKS + 1); i++) merged_u[i] = merged_d[i] = 1e30f;
    L.fill(status, &zero, 4, 4 * 4);
    L.launch(lib.get(card, "qwen4exp_prompt", "p_idx_merge"),
             {c0, c1, runs, merged_u, blocks_u, bs_u, cells_u, nc_u}, 1, 1, 1, 1024);
    L.launch(lib.get(card, "qwen4exp_capture", "p_idx_merge_dbg"),
             {c0, c1, runs, merged_d, blocks_d, bs_d, cells_d, nc_d, status}, 1, 1, 1, 1024);
    L.copy(status_h, status, 4 * 4);
    L.synchronize();
    bool ok = nc_u[0] == nc_d[0] && std::equal(cells_u, cells_u + nc_u[0], cells_d);
    if (pos0 > Q_IDX_CELLS)
      ok = ok && status_h[0] == n && status_h[1] == n && status_h[2] == 3 && status_h[3] == 0xffffffffu;
    std::printf("capture merge valid pos0 %u: %s\n", pos0, ok ? "ok" : "FAIL");
    if (!ok) failures++;
  }

  fill_cand(c0, 2500, n);
  fill_cand(c1, 2501, n);
  runs[0] = {1, 15234, 0, 0};
  for (uint32_t i = 0; i < 7; i++) {
    c1[2 + 2 * i] = 3701 + 2 * i;
    c1[3 + 2 * i] = fbits(0.25f);
  }
  L.fill(status, &zero, 4, 4 * 4);
  for (uint32_t i = 0; i < 2 * (Q_IDX_BLOCKS + 1); i++) merged_d[i] = 1e30f;
  L.launch(lib.get(card, "qwen4exp_capture", "p_idx_merge_dbg"),
           {c0, c1, runs, merged_d, blocks_d, bs_d, cells_d, nc_d, status}, 1, 1, 1, 1024);
  L.copy(status_h, status, 4 * 4);
  L.synchronize();
  bool tok = status_h[0] == n && status_h[1] == n && (status_h[2] & 1u) != 0 && (status_h[2] & 2u) == 0 &&
             ((status_h[3] >> 16) & 0xffffu) == 7;
  std::printf("capture merge torn: %s\n", tok ? "ok" : "FAIL");
  if (!tok) failures++;
  for (void *p : {(void *)c0, (void *)c1, (void *)runs, (void *)merged_u, (void *)merged_d, (void *)blocks_u,
                  (void *)blocks_d, (void *)bs_u, (void *)bs_d, (void *)cells_u, (void *)cells_d, (void *)nc_u,
                  (void *)nc_d, (void *)status, (void *)status_h})
    rt.free(p);
}

}

int main() {
  setenv("ENGINE_NO_P2P", "1", 1);
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  int failures = 0;
  capture_case(rt, lib, 0, failures);
  merge_case(rt, lib, 0, failures);
  EXPECT(failures == 0, "%d case(s) failed", failures);
  std::printf("PASS\n");
  return 0;
}
