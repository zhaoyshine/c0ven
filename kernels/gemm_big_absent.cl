// The 16-lane cards run the prompt products on gemm_f16 (kernels/gemm.cl); this module exists for their AOT build.
__kernel void gemm_big_absent(void) {}
