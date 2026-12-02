// The 16-lane cards take no big tile, so nothing packs (kernels/pack.cl); this module exists for their AOT build.
__kernel void pack_absent(void) {}
