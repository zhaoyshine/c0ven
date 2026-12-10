// Experiment: one Xe-HPG DPAS 8x16 by 16x8 k16 step per probe, to identify its summation order; see README.md.
#ifdef ENGINE_HPG
#define PROBE_SG 8
#else
#define PROBE_SG 16
#endif
__attribute__((intel_reqd_sub_group_size(PROBE_SG))) __kernel void dpas_probe(__global const int *A, __global const int *B,
                                                                             __global const float *C,
                                                                             __global float *D, uint probes) {
  const uint p = get_group_id(0);
  if (p >= probes) return;
  const uint lane = get_sub_group_local_id();
  const int8 a = vload8(0, A + ((size_t)p * PROBE_SG + lane) * 8);
  const int8 b = vload8(0, B + ((size_t)p * PROBE_SG + lane) * 8);
  const float8 c = vload8(0, C + ((size_t)p * PROBE_SG + lane) * 8);
  vstore8(intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c), 0, D + ((size_t)p * PROBE_SG + lane) * 8);
}

__attribute__((intel_reqd_sub_group_size(PROBE_SG))) __kernel void probe_lanes(__global uint *E) {
  const uint p = get_group_id(0), lane = get_sub_group_local_id();
  E[p * PROBE_SG + lane] = 1000000u * get_sub_group_size() + 1000u * get_max_sub_group_size() + lane;
}
