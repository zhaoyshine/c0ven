// The one header that names Intel's OpenCL builtins (ADR-0003).
// B60 checks: docs/measurements/MEASUREMENTS.md#2026-10-11-kernel-spike and the tests named below.
#ifndef KERNELS_BUILTINS_H
#define KERNELS_BUILTINS_H

#include "types.h"

#define SG_SIZE 16
#define REQD_SG __attribute__((intel_reqd_sub_group_size(SG_SIZE)))

// Signed 4 x int8 dot product (DP4A).
static inline int dot4(uint a, uint b) { return dot_4x8packed_ss_int(a, b); }

static inline float sg_sum(float x) { return sub_group_reduce_add(x); }
static inline float sg_max(float x) { return sub_group_reduce_max(x); }
static inline float sg_xor(float x, uint m) { return sub_group_shuffle_xor(x, m); }
static inline ulong sg_shuffle_ul(ulong x, uint lane) { return intel_sub_group_shuffle(x, lane); }
static inline uint sg_lane(void) { return get_sub_group_local_id(); }
static inline uint sg_id(void) { return get_sub_group_id(); }

// f16 at a 2-byte aligned address.
static inline float ld_half(__global const uchar *p) { return vload_half(0, (__global const half *)p); }
static inline uint ld_u32(__global const uchar *p) { return *(__global const uint *)p; }
static inline ushort ld_u16(__global const uchar *p) { return *(__global const ushort *)p; }

// Bytewise a - b on packed int8 (no borrow between bytes), in whole words: bits 0-6 of each byte from one subtraction
// that sets bit 7 of a and clears it in b, so no borrow leaves a byte, then bit 7 as a7 ^ b7 ^ the borrow into it.
// IGC compiles the char4 form to many more instructions (docs/measurements/MEASUREMENTS.md#2026-10-15-sub-bytes-words).
static inline uint sub_bytes(uint a, uint b) {
  return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
// Four sign bits to four 0x00 / 0xFF bytes.
static inline uint sign_mask4(uint bits) { return ((bits * 0x00204081u) & 0x01010101u) * 0xffu; }
// Negates the bytes of v whose sign bit is set.
static inline uint apply_signs4(uint v, uint bits) {
  uint m = sign_mask4(bits);
  return sub_bytes(v ^ m, m);
}

static inline float bf16_to_f32(ushort x) { return as_float((uint)x << 16); }

#ifndef ENGINE_HPG
// The XMX units (DPAS), sub-group of 16: C (8 x 16) += A (8 x 16) B (16 x 16). Lane i holds column i of A (a[m] =
// A[m][i]), column i of B as 8 pairs of 16-bit values (B[2p][i], B[2p + 1][i] in b[p], low half first), and column
// i of C (c[m] = C[m][i]). Checked by core/tests/gemm_test.cpp.
static inline float8 dpas_f16(short8 a, int8 b, float8 c) { return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c); }
static inline float8 dpas_bf16(short8 a, int8 b, float8 c) { return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c); }

// TF32, sub-group of 16: C (8 x 16) += A (8 x 8) B (8 x 16). Lane i holds a[j] = A[2*j + i/8][i%8]
// and column i of both B and C. The tile operations are covered by core/tests/qwen4_gdn_chunk_test.cpp.
static inline float8 xmx_dpas_tf32(float4 a, float8 b, float8 c) {
  return intel_sub_group_tf32_tf32_matrix_mad_k8(a, b, c);
}

// Take columns 0..7 or 8..15 of C as a TF32 A tile. All lanes must enter the same shuffle:
// each source column supplies its even rows to the low lanes and odd rows to the high lanes.
static inline float4 xmx_tf32_a_from_c(float8 c, uint first_col) {
  const uint lane = sg_lane();
  const float8 column = intel_sub_group_shuffle(c, first_col + (lane & 7));
  return lane < 8 ? column.s0246 : column.s1357;
}
#endif

// Sub-group block read: lane i gets p[i]. p must be 4-byte aligned.
static inline ushort sg_read_us(__global const ushort *p) { return intel_sub_group_block_read_us(p); }
// 8 values a lane, 256 bytes: lane i gets (or writes) p[16 j + i] as element j. p must be 16-byte aligned.
// Checked by core/tests/kl_test.cpp given prompt tokens, through the prompt path's p_moe_scatter.
static inline ushort8 sg_read_us8(__global const ushort *p) { return intel_sub_group_block_read_us8(p); }
static inline void sg_write_us8(__global ushort *p, ushort8 v) { intel_sub_group_block_write_us8(p, v); }
// Element j of the result: element j of x in lane `from`.
static inline ushort8 sg_shuffle_us8(ushort8 x, uint from) { return intel_sub_group_shuffle(x, from); }

// Sub-group block reads and writes of f32: lane i holds p[16 j + i] as element j. Reads need 4-byte alignment,
// writes 16-byte.
static inline float sg_read_f32(__global const float *p) {
  return as_float(intel_sub_group_block_read((__global const uint *)p));
}
static inline float2 sg_read_f32_2(__global const float *p) {
  return as_float2(intel_sub_group_block_read2((__global const uint *)p));
}
static inline float4 sg_read_f32_4(__global const float *p) {
  return as_float4(intel_sub_group_block_read4((__global const uint *)p));
}
static inline float8 sg_read_f32_8(__global const float *p) {
  return as_float8(intel_sub_group_block_read8((__global const uint *)p));
}
static inline void sg_write_f32(__global float *p, float v) {
  intel_sub_group_block_write((__global uint *)p, as_uint(v));
}
static inline void sg_write_f32_2(__global float *p, float2 v) {
  intel_sub_group_block_write2((__global uint *)p, as_uint2(v));
}
static inline void sg_write_f32_4(__global float *p, float4 v) {
  intel_sub_group_block_write4((__global uint *)p, as_uint4(v));
}
static inline void sg_write_f32_8(__global float *p, float8 v) {
  intel_sub_group_block_write8((__global uint *)p, as_uint8(v));
}

// Device core-clock counter (cl_khr_kernel_clock), provided by IGC's runtime library.
ulong __attribute__((overloadable)) clock_read_device(void);

// f32 to bf16, rounding to nearest even, NaN kept quiet (ggml's GGML_FP32_TO_BF16).
static inline ushort f32_to_bf16(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 64);
  return (ushort)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

#ifndef ENGINE_HPG
// SIMD16 attention tiles (attn_test). Element j in lane i is p[16*j + i].
static inline ushort4 sg_read_us4(__global const ushort *p) { return intel_sub_group_block_read_us4(p); }
static inline ushort8 sg_read_local_us8(__local const ushort *p) { return intel_sub_group_block_read_us8(p); }
static inline void sg_write_local_us8(__local ushort *p, ushort8 v) { intel_sub_group_block_write_us8(p, v); }
static inline float8 sg_xor_f8(float8 x, uint mask) { return intel_sub_group_shuffle_xor(x, mask); }

// 2D block reads of a 16-bit matrix: rows `pitch` bytes apart (a multiple of 64; base 64-byte aligned), `width` bytes
// and `height` rows in bounds, 0 outside. sg_load_rows32 (the A operand of four dpas calls): rows y0..y0+31, lane i
// column x0 + i, dst[r] = M[y0 + r][x0 + i].
static inline void sg_load_rows32(__global const ushort *base, uint width, uint height, uint pitch, uint x0, uint y0,
                                  ushort dst[32]) {
  intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)base, width, height, pitch, (int2)(x0, y0), dst);
}
// sg_load_cols16 (the B operand of one dpas call): 32-bit pairs x0..x0+7 of rows y0..y0+15, transposed: lane i gets
// row y0 + i, dst[p] = the pair at column x0 + p.
static inline void sg_load_cols16(__global const ushort *base, uint width, uint height, uint pitch, uint x0, uint y0,
                                  uint dst[8]) {
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)base, width, height, pitch, (int2)(x0, y0),
                                                      dst);
}

// 2D block write of a 16-bit matrix, the bounds and alignment as the reads': rows y0..y0+7, columns x0..x0+15, lane
// i writing column x0 + i, M[y0 + r][x0 + i] = src[r] (a dpas tile's layout); writes outside the bounds are dropped.
// Checked by core/tests/gemm_test.cpp.
static inline void sg_store_rows8(__global ushort *base, uint width, uint height, uint pitch, uint x0, uint y0,
                                  ushort src[8]) {
  intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)base, width, height, pitch, (int2)(x0, y0), src);
}

// SIMD16 DPAS fragments. The reads preserve fp16 or bf16 bits. Bounds and alignment as above;
// width and pitch count bytes, x counts 16-bit elements and y counts rows. Checked by gemm_test.
// A: lane i gets column x + i of eight rows.
static inline short8 sg_load_16b_8x16(__global const void *base, uint width_b, uint rows, uint pitch_b,
                                      int x, int y) {
  ushort d[8];
  intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_short8(vload8(0, d));
}

// B: lane i gets column x + i of 16 rows, consecutive rows paired low half first.
static inline int8 sg_load_16b_vnni(__global const void *base, uint width_b, uint rows, uint pitch_b,
                                    int x, int y) {
  uint d[8];
  intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_int8(vload8(0, d));
}

// Two adjacent B tiles, columns x + i and x + i + 16 for lane i, eight pairs per column.
static inline void sg_load_16b_vnni_x2(__global const ushort *base, uint width_b, uint rows, uint pitch_b,
                                       int x, int y, uint dst[16]) {
  intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), dst);
}

// Four rows of the same two columns, first column followed by the second.
static inline void sg_load_16b_4x32(__global const ushort *base, uint width_b, uint rows, uint pitch_b,
                                    int x, int y, ushort dst[8]) {
  intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), dst);
}

// B from its transpose: lane i gets 16 elements of row y + i. x must be even.
static inline int8 sg_load_16b_t16x16(__global const void *base, uint width_b, uint rows, uint pitch_b,
                                      uint x, uint y) {
  uint d[8];
  sg_load_cols16((__global const ushort *)base, width_b, rows, pitch_b, x / 2, y, d);
  return as_int8(vload8(0, d));
}

// Round the upper and lower eight rows of one FP32 column to the same pairs as sg_load_16b_vnni.
static inline int8 xmx_pack_f16_b(float8 top, float8 bottom) {
  return as_int8((uint8)(as_uint4(convert_half8(top)), as_uint4(convert_half8(bottom))));
}

// C: round each lane's eight rows to fp16 before the bounded store.
static inline void sg_store_f16_8x16(__global half *base, uint width_b, uint rows, uint pitch_b,
                                     int x, int y, float8 v) {
  ushort d[8];
  vstore8(as_ushort8(convert_half8(v)), 0, d);
  sg_store_rows8((__global ushort *)base, width_b, rows, pitch_b, (uint)x, (uint)y, d);
}

// 2D f32 tiles, rows x columns. Width and pitch are bytes, x counts floats and y counts rows.
// Alignment and bounds match the 16-bit blocks above. The 8-wide reads return one or two TF32 A tiles,
// the upper eight rows first.
static inline float4 sg_load_f32_8x8(__global const float *base, uint width_b, uint rows, uint pitch_b,
                                     int x, int y) {
  uint d[4];
  intel_sub_group_2d_block_read_32b_8r8x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_float4(vload4(0, d));
}

static inline float8 sg_load_f32_16x8(__global const float *base, uint width_b, uint rows, uint pitch_b,
                                      int x, int y) {
  uint d[8];
  intel_sub_group_2d_block_read_32b_16r8x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_float8(vload8(0, d));
}

// Lane i reads column x + i of rows y..y+7 (B or C).
static inline float8 sg_load_f32_8x16(__global const float *base, uint width_b, uint rows, uint pitch_b,
                                      int x, int y) {
  uint d[8];
  intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_float8(vload8(0, d));
}

// Transpose: lane i reads columns x..x+7 of row y + i as a B column.
static inline float8 sg_load_f32_t16x8(__global const float *base, uint width_b, uint rows, uint pitch_b,
                                       int x, int y) {
  uint d[8];
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
  return as_float8(vload8(0, d));
}

// Lane i writes column x + i of rows y..y+7.
static inline void sg_store_f32_8x16(__global float *base, uint width_b, uint rows, uint pitch_b,
                                     int x, int y, float8 v) {
  uint d[8] = {as_uint(v.s0), as_uint(v.s1), as_uint(v.s2), as_uint(v.s3),
               as_uint(v.s4), as_uint(v.s5), as_uint(v.s6), as_uint(v.s7)};
  intel_sub_group_2d_block_write_32b_8r16x1c((__global void *)base, width_b, rows, pitch_b, (int2)(x, y), d);
}
#endif

#endif
