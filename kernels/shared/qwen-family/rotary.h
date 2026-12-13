// The partial NeoX turn and interleaved time/height/width positions used by the Qwen decoders.
#ifndef KERNELS_QWEN_FAMILY_ROTARY_H
#define KERNELS_QWEN_FAMILY_ROTARY_H

// NeoX RoPE on the first Q_ROT dimensions of a head held in local memory: pairs (i, i + 32), angle
// pos * base^(-2i / 64) (section 3.3), scaled by fs and the range yl to yh past the trained context (rope_scaling.h). Every
// work-item of the group calls it; d is its dimension.
static inline float rope(__local const float *x, uint d, uint pos, float fs, uint yl, uint yh) {
  if (d >= Q_ROT) return x[d];
  uint i = d % (Q_ROT / 2);
  float theta = q_yarn_theta((float)pos * pow(Q_ROPE_BASE, -2.0f * (float)i / (float)Q_ROT), i, fs, yl, yh);
  float m = q_yarn_scale(fs), c = cos(theta) * m, s = sin(theta) * m;
  return d < Q_ROT / 2 ? x[i] * c - x[i + Q_ROT / 2] * s : x[i] * s + x[i + Q_ROT / 2] * c;
}

// Interleaved M-RoPE (docs/spec/MODEL_VISION.md, section 4.2): pair i turns by the height position when i % 3 is 1
// and i < 3 Q_ROPE_SEC_H, by the width position when i % 3 is 2 and i < 3 Q_ROPE_SEC_W (30), by the time position
// otherwise. With t = h = w it is rope().
static inline float rope3(__local const float *x, uint d, uint t, uint h, uint w, float fs, uint yl, uint yh) {
  uint i = d % (Q_ROT / 2), m = i % 3;
  return rope(x, d, (m == 1 && i < 3 * Q_ROPE_SEC_H) ? h : (m == 2 && i < 3 * Q_ROPE_SEC_W) ? w : t, fs, yl, yh);
}

// Interleaved M-RoPE, as in layer.cl, by the positions of cell e of the chunk's table (step.h: (t, h, w, 0) per cell
// from the chunk's first block).
static inline float rope_at(__local const float *x, uint d, __global const uint *ppos, uint e, float fs, uint yl,
                            uint yh) {
  uint i = d % (Q_ROT / 2), m = i % 3;
  return rope(x, d, ppos[4 * e + ((m == 1 && i < 3 * Q_ROPE_SEC_H) ? 1 : (m == 2 && i < 3 * Q_ROPE_SEC_W) ? 2 : 0)], fs, yl,
              yh);
}

#endif
