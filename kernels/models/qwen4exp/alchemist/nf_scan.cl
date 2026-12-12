// A block of fp16 values and whether any of them is inf or NaN, as one word. The caller keeps a word per block, so a
// chunk can name the first exchange whose partial carried a NaN without keeping 48 layers of exchanges. fp16 has no
// finite value whose exponent is all ones, so the test reads the bits and needs no conversion.
__kernel void nf_scan(__global const ushort *x, uint n, __global uint *flag) {
  const uint g = get_global_id(0), gs = get_global_size(0);
  for (uint i = g; i < n; i += gs)
    if ((x[i] & 0x7c00u) == 0x7c00u) {
      atomic_or(flag, 1u);
      return;
    }
}
