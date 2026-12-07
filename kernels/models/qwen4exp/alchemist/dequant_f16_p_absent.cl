// The 16-lane cards take no big tile, so nothing dequantises into its layout; this module exists for their AOT build.
__kernel void dequant_f16_p_absent(void) {}
