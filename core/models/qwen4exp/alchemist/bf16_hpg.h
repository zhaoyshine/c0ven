// The launches of bf16_hpg.cl and hc_up_mix_hpg.cl: one place for the ksplit a shape takes and the grid each kernel
// needs. Callers gate on alchemist_pref_on().
#pragma once

#include <cstdint>
#include <string>

#include "step.h"
#include "ze/ze.h"

namespace engine::alchemist {

// The module of kernels/models/qwen4exp/alchemist/bf16_hpg.cl for a list of W rows: the build for 8 rows, whose
// kernels hold half the accumulators, or the one for 16. As rows_module() picks common's.
inline std::string bf16_hpg_module(uint32_t W) {
  return W <= STEP_NARROW_ROWS ? "qwen4exp_bf16_hpg_r8" : "qwen4exp_bf16_hpg";
}


// mv_bf16_ks_hpg's K split: 8 for the few rows and the long rows, else 4; halved until 16 * ks divides K.
inline uint32_t bf16_ks_hpg(uint32_t rows, uint32_t K) {
  uint32_t ks = (rows < 128 || K >= 8192) ? 8u : 4u;
  while (ks > 1 && K % (16u * ks) != 0) ks /= 2;
  return ks;
}

// y[t * y_stride + r] = post(scale * W[r] . xb[t]) for W's rows x K bf16 and xb's *nrows bf16 rows of K, post over
// the rows below post_rows (bf16 copies into yb, rows post_rows apart, when it is set). Rows up to 1024 take a
// work-group each and split K across bf16_ks_hpg(rows, K) sub-groups; more rows take two a sub-group with the whole K.
// K a multiple of 16. A kernel holds STEP_ROWS rows in registers, the rows its module is built for, so *nrows is at
// most that: kern's module is rows_module("qwen4exp_bf16_hpg", W), as the common module is. kern maps a kernel name to
// its handle.
template <class KernelFn>
void launch_bf16_hpg(ze::List &L, KernelFn &&kern, const uint16_t *W, uint32_t rows, uint32_t K, const uint16_t *xb,
                     const uint32_t *nrows, float *y, uint32_t y_stride, uint32_t mode, float scale,
                     uint32_t post_rows, uint16_t *yb, ze_event_handle_t signal = nullptr) {
  if (rows <= 1024) {
    const uint32_t ks = bf16_ks_hpg(rows, K);
    L.launch(kern("mv_bf16_ks_hpg"), {W, rows, K, K, xb, nrows, y, y_stride, mode, scale, post_rows, ks, yb}, rows, 1,
             1, 16 * ks, 1, 1, signal);
  } else {
    L.launch(kern("mv_bf16_hpg"), {W, rows, K, K, xb, nrows, y, y_stride, mode, scale, post_rows, yb}, (rows + 7) / 8,
             1, 1, 64, 1, 1, signal);
  }
}

// hc_up_mix_hpg: the up projection of lrb's bf16 rows of Q_HC_LR and the mix into x, xa8 and xbf16. hc_dim is the
// hyper-connections' Q_HC * Q_EMBD, so that hc_dim / 128 is the Q_EMBD / 32 work-groups the kernel covers; each takes
// 32 of the Q_EMBD values, its 16 sub-groups 2 each.
template <class KernelFn>
void launch_hc_up_mix_hpg(ze::List &L, KernelFn &&kern, const uint16_t *up, const uint16_t *lrb16, const float *n,
                          const StepPlan *plan, float *x, uint8_t *xa8, uint16_t *xbf16, uint32_t hc_dim) {
  L.launch(kern("hc_up_mix_hpg"), {up, lrb16, n, plan, x, xa8, xbf16}, hc_dim / 128, 1, 1, 256);
}

}  // namespace engine::alchemist
