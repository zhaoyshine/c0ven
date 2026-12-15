// Expose each Xe2 fragment separately so gemm_test can check its lane order without a compensating transpose.
#include "builtins.h"

REQD_SG __kernel void xmx_tiles_test(__global const half *src, __global const float *cols, uint rows, uint width_b,
                                     __global ushort *fragments, __global half *dst) {
#ifndef ENGINE_HPG
  const uint lane = sg_lane();
  // Keep the pitch at 64 elements even when the logical right edge cuts through the tile.
  vstore8(as_ushort8(sg_load_16b_8x16(src, width_b, rows, 128, 16, 1)), lane, fragments);
  vstore16(as_ushort16(sg_load_16b_vnni(src, width_b, rows, 128, 16, 1)), lane, fragments + 128);
  vstore16(as_ushort16(sg_load_16b_t16x16(src, width_b, rows, 128, 16, 1)), lane, fragments + 384);
  const float8 top = vload8(2 * lane, cols), bottom = vload8(2 * lane + 1, cols);
  vstore16(as_ushort16(xmx_pack_f16_b(top, bottom)), lane, fragments + 640);
  sg_store_f16_8x16(dst, width_b, rows, 128, 16, 1, top);
#endif
}
