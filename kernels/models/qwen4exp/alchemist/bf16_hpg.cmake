# ALCHEMIST_PREF_ON's BF16 products (bf16_hpg.cl) and hc_up_mix (hc_up_mix_hpg.cl). A product holds a step's rows in
# registers, so it has the two builds the step kernels have: for the steps of up to 8 rows (_r8) and of up to 16.
# hc_up_mix reads 8 rows at a time and needs one build.
engine_add_kernel_module(qwen4exp_bf16_hpg SOURCE kernels/models/qwen4exp/alchemist/bf16_hpg.cl)
engine_add_kernel_module(qwen4exp_bf16_hpg_r8 SOURCE kernels/models/qwen4exp/alchemist/bf16_hpg.cl OPTIONS -DSTEP_ROWS=8)
engine_add_kernel_module(qwen4exp_hc_up_hpg SOURCE kernels/models/qwen4exp/alchemist/hc_up_mix_hpg.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
