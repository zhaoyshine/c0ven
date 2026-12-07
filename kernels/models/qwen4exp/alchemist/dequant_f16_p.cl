// The fork's dequantisation of a quantised weight straight into kernels/gemm_big.cl's DPAS B layout: as
// kernels/quant/qgemm.cl's dequant_f16, one sub-group a unit and a block write a 16-value step.
#include "decode.h"

#include "xmx.h"

#define QG_SG (64 / XMX_LANES)

REQD_XMX_SG __kernel void dequant_f16_p(__global const uchar *W, uint rows, uint bpr, uint b0, uint units,
                                        __global uint *out, uint ksteps, __global const uchar *grids) {
  LOAD_GRID(grids)
  const uint u = get_group_id(0) * QG_SG + sg_id();
  if (u >= units) return;
  const uint lane = sg_lane(), rg = get_group_id(1), r = rg * XMX_LANES + lane;
  uint p[16];
  for (uint j = 0; j < 16; j++) p[j] = 0;
  if (r < rows) {
    uint w[8];
    float lo, hi, mn, mh;
    decode_unit(W, (ulong)rows * bpr, (ulong)r * bpr + b0 + u / UNITS_PER_BLOCK, u % UNITS_PER_BLOCK, w, &lo, &hi, &mn,
                &mh GRID_ARG);
    for (uint j = 0; j < 16; j++) {
      float sc = j < 8 ? lo : hi, m = j < 8 ? mn : mh;
      float v0 = sc * (float)(char)((w[j / 2] >> (16 * (j & 1))) & 0xff) - m;
      float v1 = sc * (float)(char)((w[j / 2] >> (16 * (j & 1) + 8)) & 0xff) - m;
      p[j] = (uint)as_ushort(convert_half(v0)) | ((uint)as_ushort(convert_half(v1)) << 16);
    }
  }
  intel_sub_group_block_write8(out + ((size_t)rg * ksteps + 2 * u) * 64,
                              as_uint8((int8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7])));
  intel_sub_group_block_write8(out + ((size_t)rg * ksteps + 2 * u + 1) * 64,
                              as_uint8((int8)(p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15])));
}
