# ALCHEMIST_PREF_ON's BF16 products (bf16_hpg.cl) and hc_up_mix (hc_up_mix_hpg.cl). Neither reads STEP_ROWS: one build
# each covers every step width.
engine_add_kernel_module(qwen4exp_bf16_hpg SOURCE kernels/models/qwen4exp/alchemist/bf16_hpg.cl)
engine_add_kernel_module(qwen4exp_hc_up_hpg SOURCE kernels/models/qwen4exp/alchemist/hc_up_mix_hpg.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
