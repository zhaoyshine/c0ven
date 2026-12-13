#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

float bf16_to_f32(uint16_t x) {
  const uint32_t u = (uint32_t)x << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t ordered(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

uint16_t rand_bf16(std::mt19937 &rng) {
  const uint32_t sign = rng() & 1u, exp = 121u + rng() % 13u, mant = rng() & 0x7fu;
  return (uint16_t)((sign << 15) | (exp << 7) | mant);
}

float seq(const float *p, uint32_t n, float acc) {
  float s = acc;
  for (uint32_t i = 0; i < n; i++) s = s + p[i];
  return s;
}

float sum_seq(const float *p, uint32_t n) { return seq(p, n, 0.0f); }

float sum_tree(const float *p, uint32_t n) {
  float t[16];
  for (uint32_t i = 0; i < n; i++) t[i] = p[i];
  for (uint32_t st = 1; st < n; st <<= 1)
    for (uint32_t i = 0; i < n; i++)
      if ((i & st) == 0) t[i] = t[i] + t[i | st];
  return t[0];
}

struct Parts {
  float g[8];
  uint32_t n;
};

Parts groups(const float *p, uint32_t n, uint32_t stride, bool tree) {
  Parts q{};
  q.n = n;
  for (uint32_t i = 0; i < n; i++) q.g[i] = tree ? sum_tree(p + i * stride, stride) : sum_seq(p + i * stride, stride);
  return q;
}

float combine(const Parts &q, bool tree, float acc) {
  float t[8];
  for (uint32_t i = 0; i < q.n; i++) t[i] = q.g[i];
  if (tree) {
    for (uint32_t st = 1; st < q.n; st <<= 1)
      for (uint32_t i = 0; i < q.n; i++)
        if ((i & st) == 0) t[i] = t[i] + t[i | st];
    return acc + t[0];
  }
  return seq(t, q.n, acc);
}

enum Cand {
  SEQ_ACC_START,
  SEQ_ACC_END,
  TREE_ACC_END,
  HALF8_SEQ_ACC_END,
  HALF8_TREE_ACC_END,
  QCONS_SEQ_SEQ_ACC_END,
  QCONS_SEQ_TREE_ACC_END,
  QCONS_TREE_SEQ_ACC_END,
  QCONS_TREE_TREE_ACC_END,
  QSTRIDE_SEQ_SEQ_ACC_END,
  QSTRIDE_SEQ_TREE_ACC_END,
  QSTRIDE_TREE_SEQ_ACC_END,
  QSTRIDE_TREE_TREE_ACC_END,
  PAIR_SEQ_ACC_END,
  PAIR_TREE_ACC_END,
  QCONS_SEQ_ACC_START,
  QSTRIDE_SEQ_ACC_START,
  HALF8_SEQ_ACC_START,
  PAIR_SEQ_ACC_START,
  EXACT_DOT_THEN_ACC,
  EXACT_DOT_PLUS_ACC,
  EVENODD_SEQ_ACC_END,
  EVENODD_EXACT_ACC_END,
  STRIDE4_EXACT_SEQ_ACC_END,
  STRIDE4_EXACT_TREE_ACC_END,
  CONS4_EXACT_SEQ_ACC_END,
  CONS4_EXACT_TREE_ACC_END,
  PAIR_EXACT_SEQ_ACC_END,
  PAIR_EXACT_TREE_ACC_END,
  FP32PARTS_STRIDE4_EXACT_ACC,
  FP32PARTS_CONS4_EXACT_ACC,
  EXACT_RZ_PLUS_ACC,
  EXACT_RZ_DOT_THEN_ACC,
  HALF8_EXACT_ACC_END,
  HALF8_EXACT_ACC_START,
  N_FIXED,
  FIXED_BASE = N_FIXED,               // 9 widths x 2 roundings
  TREE_ACC_LEAF = FIXED_BASE + 18,    // 16 leaves
  SEQ_ACC_AT = TREE_ACC_LEAF + 16,    // 16 positions
  N_CAND = SEQ_ACC_AT + 16
};

const char *cand_name(int c) {
  static const char *names[] = {
      "seq acc start",
      "seq acc end",
      "tree acc end",
      "half8 seq acc end",
      "half8 tree acc end",
      "quad-cons seq seq acc end",
      "quad-cons seq tree acc end",
      "quad-cons tree seq acc end",
      "quad-cons tree tree acc end",
      "quad-stride seq seq acc end",
      "quad-stride seq tree acc end",
      "quad-stride tree seq acc end",
      "quad-stride tree tree acc end",
      "pair seq acc end",
      "pair tree acc end",
      "quad-cons seq acc start",
      "quad-stride seq acc start",
      "half8 seq acc start",
      "pair seq acc start",
      "exact dot then acc",
      "exact dot plus acc",
      "even-odd seq acc end",
      "even-odd exact acc end",
      "stride-4 exact seq acc end",
      "stride-4 exact tree acc end",
      "cons-4 exact seq acc end",
      "cons-4 exact tree acc end",
      "pair exact seq acc end",
      "pair exact tree acc end",
      "fp32 stride-4 parts exact acc",
      "fp32 cons-4 parts exact acc",
      "exact RZ plus acc",
      "exact RZ dot then acc",
      "half8 exact acc end",
      "half8 exact acc start",
  };
  static char buf[64];
  if (c >= FIXED_BASE && c < TREE_ACC_LEAF) {
    std::snprintf(buf, sizeof buf, "fixed w%d %s", 24 + (c - FIXED_BASE) / 2, (c - FIXED_BASE) & 1 ? "rn" : "trunc");
    return buf;
  }
  if (c >= TREE_ACC_LEAF && c < SEQ_ACC_AT) {
    std::snprintf(buf, sizeof buf, "tree acc leaf %d", c - TREE_ACC_LEAF);
    return buf;
  }
  if (c >= SEQ_ACC_AT) {
    std::snprintf(buf, sizeof buf, "seq acc at %d", c - SEQ_ACC_AT);
    return buf;
  }
  return c < (int)(sizeof names / sizeof names[0]) ? names[c] : "?";
}

float rz(double x) {
  float f = (float)x;
  if (std::fabs((double)f) > std::fabs(x)) f = std::nextafter(f, 0.0f);
  return f;
}

float fixed_dot(const float *p, float acc, int w, bool rn) {
  double t[17];
  for (uint32_t i = 0; i < 16; i++) t[i] = p[i];
  t[16] = acc;
  double m = 0.0;
  for (uint32_t i = 0; i < 17; i++) m = std::max(m, std::fabs(t[i]));
  if (m == 0.0) return 0.0f;
  const int e = std::ilogb(m);
  long long s = 0;
  for (uint32_t i = 0; i < 17; i++) {
    double v = std::ldexp(t[i], w - e);
    v = rn ? std::nearbyint(v) : std::trunc(v);
    s += (long long)v;
  }
  return (float)std::ldexp((double)s, e - w);
}

float eval(int c, const float *p, float acc) {
  if (c >= FIXED_BASE && c < TREE_ACC_LEAF) {
    const int w = 24 + (c - FIXED_BASE) / 2;
    const bool rn = ((c - FIXED_BASE) & 1) != 0;
    return fixed_dot(p, acc, w, rn);
  }
  switch (c) {
    case SEQ_ACC_START:
      return seq(p, 16, acc);
    case SEQ_ACC_END:
      return sum_seq(p, 16) + acc;
    case TREE_ACC_END:
      return sum_tree(p, 16) + acc;
    case HALF8_SEQ_ACC_END: {
      const float h0 = sum_seq(p, 8), h1 = sum_seq(p + 8, 8);
      return (h0 + h1) + acc;
    }
    case HALF8_TREE_ACC_END: {
      const float h0 = sum_tree(p, 8), h1 = sum_tree(p + 8, 8);
      return (h0 + h1) + acc;
    }
    case QCONS_SEQ_SEQ_ACC_END:
      return combine(groups(p, 4, 4, false), false, acc);
    case QCONS_SEQ_TREE_ACC_END:
      return combine(groups(p, 4, 4, false), true, acc);
    case QCONS_TREE_SEQ_ACC_END:
      return combine(groups(p, 4, 4, true), false, acc);
    case QCONS_TREE_TREE_ACC_END:
      return combine(groups(p, 4, 4, true), true, acc);
    case QSTRIDE_SEQ_SEQ_ACC_END: {
      Parts q{};
      q.n = 4;
      for (uint32_t i = 0; i < 4; i++) q.g[i] = p[i] + p[i + 4] + p[i + 8] + p[i + 12];
      return combine(q, false, acc);
    }
    case QSTRIDE_SEQ_TREE_ACC_END: {
      Parts q{};
      q.n = 4;
      for (uint32_t i = 0; i < 4; i++) q.g[i] = p[i] + p[i + 4] + p[i + 8] + p[i + 12];
      return combine(q, true, acc);
    }
    case QSTRIDE_TREE_SEQ_ACC_END:
    case QSTRIDE_TREE_TREE_ACC_END: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) {
        float t[4] = {p[i], p[i + 4], p[i + 8], p[i + 12]};
        for (uint32_t st = 1; st < 4; st <<= 1)
          for (uint32_t j = 0; j < 4; j++)
            if ((j & st) == 0) t[j] = t[j] + t[j | st];
        g[i] = t[0];
      }
      if (c == QSTRIDE_TREE_SEQ_ACC_END) return seq(g, 4, acc);
      return ((g[0] + g[1]) + (g[2] + g[3])) + acc;
    }
    case PAIR_SEQ_ACC_END:
      return combine(groups(p, 8, 2, false), false, acc);
    case PAIR_TREE_ACC_END:
      return combine(groups(p, 8, 2, false), true, acc);
    case QCONS_SEQ_ACC_START: {
      Parts q = groups(p, 4, 4, false);
      q.g[0] = q.g[0] + acc;
      return combine(q, false, 0.0f);
    }
    case QSTRIDE_SEQ_ACC_START: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) g[i] = p[i] + p[i + 4] + p[i + 8] + p[i + 12];
      g[0] = g[0] + acc;
      return seq(g, 4, 0.0f);
    }
    case HALF8_SEQ_ACC_START: {
      const float h0 = seq(p, 8, acc), h1 = sum_seq(p + 8, 8);
      return h0 + h1;
    }
    case PAIR_SEQ_ACC_START: {
      Parts q = groups(p, 8, 2, false);
      q.g[0] = q.g[0] + acc;
      return combine(q, false, 0.0f);
    }
    case EXACT_DOT_THEN_ACC: {
      double s = 0.0;
      for (uint32_t i = 0; i < 16; i++) s += (double)p[i];
      return (float)s + acc;
    }
    case EXACT_DOT_PLUS_ACC: {
      double s = (double)acc;
      for (uint32_t i = 0; i < 16; i++) s += (double)p[i];
      return (float)s;
    }
    case EVENODD_SEQ_ACC_END: {
      float e = 0.0f, o = 0.0f;
      for (uint32_t i = 0; i < 8; i++) {
        e = e + p[2 * i];
        o = o + p[2 * i + 1];
      }
      return (e + o) + acc;
    }
    case EVENODD_EXACT_ACC_END: {
      double e = 0.0, o = 0.0;
      for (uint32_t i = 0; i < 8; i++) {
        e += (double)p[2 * i];
        o += (double)p[2 * i + 1];
      }
      return ((float)e + (float)o) + acc;
    }
    case STRIDE4_EXACT_SEQ_ACC_END:
    case STRIDE4_EXACT_TREE_ACC_END: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) {
        double t = 0.0;
        for (uint32_t j = 0; j < 4; j++) t += (double)p[i + 4 * j];
        g[i] = (float)t;
      }
      if (c == STRIDE4_EXACT_SEQ_ACC_END) return seq(g, 4, acc);
      return ((g[0] + g[1]) + (g[2] + g[3])) + acc;
    }
    case CONS4_EXACT_SEQ_ACC_END:
    case CONS4_EXACT_TREE_ACC_END: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) {
        double t = 0.0;
        for (uint32_t j = 0; j < 4; j++) t += (double)p[4 * i + j];
        g[i] = (float)t;
      }
      if (c == CONS4_EXACT_SEQ_ACC_END) return seq(g, 4, acc);
      return ((g[0] + g[1]) + (g[2] + g[3])) + acc;
    }
    case PAIR_EXACT_SEQ_ACC_END:
    case PAIR_EXACT_TREE_ACC_END: {
      float g[8];
      for (uint32_t i = 0; i < 8; i++) g[i] = (float)((double)p[2 * i] + (double)p[2 * i + 1]);
      if (c == PAIR_EXACT_SEQ_ACC_END) return seq(g, 8, acc);
      return combine(groups(p, 8, 2, false), true, acc);
    }
    case FP32PARTS_STRIDE4_EXACT_ACC: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) g[i] = p[i] + p[i + 4] + p[i + 8] + p[i + 12];
      double s = (double)acc;
      for (uint32_t i = 0; i < 4; i++) s += (double)g[i];
      return (float)s;
    }
    case FP32PARTS_CONS4_EXACT_ACC: {
      float g[4];
      for (uint32_t i = 0; i < 4; i++) g[i] = p[4 * i] + p[4 * i + 1] + p[4 * i + 2] + p[4 * i + 3];
      double s = (double)acc;
      for (uint32_t i = 0; i < 4; i++) s += (double)g[i];
      return (float)s;
    }
    case EXACT_RZ_PLUS_ACC: {
      double s = (double)acc;
      for (uint32_t i = 0; i < 16; i++) s += (double)p[i];
      return rz(s);
    }
    case EXACT_RZ_DOT_THEN_ACC: {
      double s = 0.0;
      for (uint32_t i = 0; i < 16; i++) s += (double)p[i];
      return rz(s) + acc;
    }
    case HALF8_EXACT_ACC_END:
    case HALF8_EXACT_ACC_START: {
      double e = 0.0, o = 0.0;
      for (uint32_t i = 0; i < 8; i++) e += (double)p[i];
      for (uint32_t i = 8; i < 16; i++) o += (double)p[i];
      if (c == HALF8_EXACT_ACC_END) return ((float)e + (float)o) + acc;
      return ((float)e + acc) + (float)o;
    }
    default:
      break;
  }
  if (c >= TREE_ACC_LEAF && c < TREE_ACC_LEAF + 16) {
    const uint32_t at = (uint32_t)(c - TREE_ACC_LEAF);
    float t[16];
    for (uint32_t i = 0; i < 16; i++) t[i] = p[i];
    t[at] = t[at] + acc;
    for (uint32_t st = 1; st < 16; st <<= 1)
      for (uint32_t i = 0; i < 16; i++)
        if ((i & st) == 0) t[i] = t[i] + t[i | st];
    return t[0];
  }
  if (c >= SEQ_ACC_AT) {
    const uint32_t at = (uint32_t)(c - SEQ_ACC_AT);
    float s = 0.0f;
    for (uint32_t i = 0; i < 16; i++) {
      if (i == at) s = s + acc;
      s = s + p[i];
    }
    if (at == 16) s = s + acc;
    return s;
  }
  return 0.0f;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);

  const uint32_t P = 8192;
  std::vector<uint32_t> A((size_t)P * 64), B((size_t)P * 64);
  std::vector<float> C((size_t)P * 64), D((size_t)P * 64, 0.0f);
  std::vector<uint16_t> a16((size_t)P * 128), b16((size_t)P * 128);
  std::mt19937 rng(20261209);
  std::uniform_real_distribution<float> uc(-4.0f, 4.0f);
  for (uint32_t p = 0; p < P; p++) {
    for (uint32_t r = 0; r < 8; r++)
      for (uint32_t k = 0; k < 16; k++) a16[((size_t)p * 8 + r) * 16 + k] = rand_bf16(rng);
    for (uint32_t c = 0; c < 8; c++)
      for (uint32_t k = 0; k < 16; k++) b16[((size_t)p * 8 + c) * 16 + k] = rand_bf16(rng);
    for (uint32_t lane = 0; lane < 8; lane++) {
      for (uint32_t m = 0; m < 8; m++) {
        const uint16_t a0 = a16[((size_t)p * 8 + m) * 16 + 2 * lane];
        const uint16_t a1 = a16[((size_t)p * 8 + m) * 16 + 2 * lane + 1];
        A[((size_t)p * 8 + lane) * 8 + m] = (uint32_t)a0 | ((uint32_t)a1 << 16);
        C[((size_t)p * 8 + lane) * 8 + m] = uc(rng);
      }
      for (uint32_t j = 0; j < 8; j++) {
        const uint16_t b0 = b16[((size_t)p * 8 + lane) * 16 + 2 * j];
        const uint16_t b1 = b16[((size_t)p * 8 + lane) * 16 + 2 * j + 1];
        B[((size_t)p * 8 + lane) * 8 + j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
      }
    }
  }

  auto *dA = static_cast<uint32_t *>(rt.alloc_device(card, A.size() * 4));
  auto *dB = static_cast<uint32_t *>(rt.alloc_device(card, B.size() * 4));
  auto *dC = static_cast<float *>(rt.alloc_device(card, C.size() * 4));
  auto *dD = static_cast<float *>(rt.alloc_device(card, D.size() * 4));
  L.copy(dA, A.data(), A.size() * 4);
  L.copy(dB, B.data(), B.size() * 4);
  L.copy(dC, C.data(), C.size() * 4);
  L.synchronize();
  L.launch(lib.get(card, "dpas_probe", "dpas_probe"), {dA, dB, dC, dD, P}, P, 1, 1, 8);
  L.copy(D.data(), dD, D.size() * 4);
  L.synchronize();

  {
    uint32_t lanes[16] = {};
    auto *dE = static_cast<uint32_t *>(rt.alloc_device(card, sizeof lanes));
    L.copy(dE, lanes, sizeof lanes);
    L.launch(lib.get(card, "dpas_probe", "probe_lanes"), {dE}, 2, 1, 1, 8);
    L.copy(lanes, dE, sizeof lanes);
    L.synchronize();
    std::printf("probe lanes:");
    for (uint32_t i = 0; i < 16; i++) std::printf(" %u", lanes[i]);
    std::printf("\n");
    rt.free(dE);
  }

  {
    std::printf("first probe: A row0 %g %g .., B col0 %g %g .., C %g, D %g %g %g\n", bf16_to_f32(a16[0]),
                bf16_to_f32(a16[1]), bf16_to_f32(b16[0]), bf16_to_f32(b16[1]), C[0], D[0], D[1], D[2]);
    double s = (double)C[0];
    for (uint32_t k = 0; k < 16; k++) s += (double)bf16_to_f32(a16[k]) * (double)bf16_to_f32(b16[k]);
    std::printf("  exact row0 col0 %g\n", s);
    for (uint32_t r = 0; r < 8; r++) {
      for (uint32_t c = 0; c < 8; c++) {
        double t = (double)C[c * 8 + r];
        for (uint32_t k = 0; k < 16; k++)
          t += (double)bf16_to_f32(a16[r * 16 + k]) * (double)bf16_to_f32(b16[c * 16 + k]);
        std::printf(" %10.4g", t);
      }
      std::printf("   |");
      for (uint32_t c = 0; c < 8; c++) std::printf(" %10.4g", D[c * 8 + r]);
      std::printf("\n");
    }
  }

  std::vector<size_t> hits(N_CAND, 0);
  std::vector<uint32_t> worst(N_CAND, 0);
  const size_t total = (size_t)P * 64;
  size_t nan_got = 0, nan_tree = 0;
  float p[16];
  for (uint32_t q = 0; q < P; q++)
    for (uint32_t r = 0; r < 8; r++)
      for (uint32_t c = 0; c < 8; c++) {
        for (uint32_t k = 0; k < 16; k++)
          p[k] = bf16_to_f32(a16[((size_t)q * 8 + r) * 16 + k]) * bf16_to_f32(b16[((size_t)q * 8 + c) * 16 + k]);
        const float acc = C[((size_t)q * 8 + c) * 8 + r];
        const float got = D[((size_t)q * 8 + c) * 8 + r];
        if (std::isnan(got)) nan_got++;
        if (std::isnan(eval(TREE_ACC_END, p, acc))) nan_tree++;
        for (int cand = 0; cand < (int)N_CAND; cand++) {
          const float v = eval(cand, p, acc);
          if (fbits(v) == fbits(got)) {
            hits[cand]++;
          } else {
            const uint32_t x = ordered(fbits(v)), y = ordered(fbits(got));
            const uint32_t u = x > y ? x - y : y - x;
            if (u > worst[cand]) worst[cand] = u;
          }
        }
      }

  std::vector<int> order(N_CAND);
  for (int i = 0; i < (int)N_CAND; i++) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return hits[x] > hits[y]; });
  std::printf("dpas probe: %u probes, %zu products, nan got %zu tree %zu\n", P, total, nan_got, nan_tree);
  for (int i = 0; i < (int)N_CAND; i++) {
    const int c = order[i];
    std::printf("  %-32s %9zu %6.2f%%  worst %u ULP\n", cand_name(c), hits[c], 100.0 * (double)hits[c] / (double)total,
                worst[c]);
    if (i == 9) std::printf("  ...\n");
  }

  rt.free(dA);
  rt.free(dB);
  rt.free(dC);
  rt.free(dD);
  return 0;
}
