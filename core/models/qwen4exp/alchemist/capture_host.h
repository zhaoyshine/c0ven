#pragma once

#include <cstddef>
#include <cstdint>

#include "models/qwen4exp/alchemist/capture.h"

namespace engine::alchemist {

struct CaptureLayout {
  size_t meta = 0, cells = 0, status = 0, cand = 0, qt = 0, q = 0, o16 = 0, o16_live = 0, part = 0, pex = 0, kh = 0,
         vh = 0, khost = 0, vhost = 0, ptab = 0, cellmap = 0, merged = 0, blocks = 0, bscores = 0, rrow = 0,
         srow = 0, total = 0;
};

inline size_t capture_align(size_t x) { return (x + 255) & ~size_t(255); }

inline CaptureLayout capture_layout(uint32_t nq, uint32_t hp, uint32_t nkv, uint32_t embd, uint32_t hc_dim,
                                    uint32_t s_stride, uint32_t rows) {
  CaptureLayout l;
  size_t at = 0;
  auto take = [&](size_t bytes) {
    at = capture_align(at);
    size_t off = at;
    at += bytes;
    return off;
  };
  l.meta = take(sizeof(CaptureMeta));
  l.cells = take((size_t)Q_IDX_CELLS * 4);
  l.status = take(4 * 4);
  l.cand = take((size_t)2 * CAP_CAND * 4);
  l.qt = take((size_t)hp * Q_ATT_D * 2);
  l.q = take((size_t)nq * 2 * Q_ATT_D * 4);
  l.o16 = take((size_t)nq * Q_ATT_D * 2);
  l.o16_live = take((size_t)nq * Q_ATT_D * 2);
  l.part = take((size_t)embd * 2);
  l.pex = take((size_t)embd * 2);
  l.kh = take((size_t)Q_IDX_CELLS * nkv * Q_ATT_D * 2);
  l.vh = take((size_t)Q_IDX_CELLS * nkv * Q_ATT_D * 2);
  l.khost = take((size_t)Q_IDX_CELLS * nkv * KV_HEAD_BYTES);
  l.vhost = take((size_t)Q_IDX_CELLS * nkv * KV_HEAD_BYTES);
  l.ptab = take(((size_t)rows / KV_PAGE_CELLS + 2) * 4);
  l.cellmap = take((size_t)Q_IDX_CELLS * 4 * 4);
  l.merged = take((size_t)2 * (Q_IDX_BLOCKS + 1) * 4);
  l.blocks = take((size_t)(Q_IDX_BLOCKS + 1) * 4);
  l.bscores = take((size_t)(Q_IDX_BLOCKS + 1) * 4);
  l.rrow = take((size_t)hc_dim * 4);
  l.srow = take((size_t)s_stride * 4);
  l.total = capture_align(at);
  return l;
}

struct CapturePointers {
  CaptureMeta *meta = nullptr;
  uint32_t *cells = nullptr, *status = nullptr, *cand = nullptr, *ptab = nullptr, *cellmap = nullptr,
           *blocks = nullptr;
  uint16_t *qt = nullptr, *o16 = nullptr, *o16_live = nullptr, *part = nullptr, *pex = nullptr, *kh = nullptr,
           *vh = nullptr;
  float *q = nullptr, *merged = nullptr, *bscores = nullptr, *rrow = nullptr, *srow = nullptr;
  uint8_t *khost = nullptr, *vhost = nullptr;
};

inline CapturePointers capture_pointers(uint8_t *dump, const CaptureLayout &l) {
  CapturePointers p;
  p.meta = reinterpret_cast<CaptureMeta *>(dump + l.meta);
  p.cells = reinterpret_cast<uint32_t *>(dump + l.cells);
  p.status = reinterpret_cast<uint32_t *>(dump + l.status);
  p.cand = reinterpret_cast<uint32_t *>(dump + l.cand);
  p.ptab = reinterpret_cast<uint32_t *>(dump + l.ptab);
  p.cellmap = reinterpret_cast<uint32_t *>(dump + l.cellmap);
  p.blocks = reinterpret_cast<uint32_t *>(dump + l.blocks);
  p.qt = reinterpret_cast<uint16_t *>(dump + l.qt);
  p.o16 = reinterpret_cast<uint16_t *>(dump + l.o16);
  p.o16_live = reinterpret_cast<uint16_t *>(dump + l.o16_live);
  p.part = reinterpret_cast<uint16_t *>(dump + l.part);
  p.pex = reinterpret_cast<uint16_t *>(dump + l.pex);
  p.kh = reinterpret_cast<uint16_t *>(dump + l.kh);
  p.vh = reinterpret_cast<uint16_t *>(dump + l.vh);
  p.q = reinterpret_cast<float *>(dump + l.q);
  p.merged = reinterpret_cast<float *>(dump + l.merged);
  p.bscores = reinterpret_cast<float *>(dump + l.bscores);
  p.rrow = reinterpret_cast<float *>(dump + l.rrow);
  p.srow = reinterpret_cast<float *>(dump + l.srow);
  p.khost = dump + l.khost;
  p.vhost = dump + l.vhost;
  return p;
}

}  // namespace engine::alchemist
