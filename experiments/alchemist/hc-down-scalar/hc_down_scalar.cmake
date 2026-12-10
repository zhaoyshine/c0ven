# Experiment: hc_down's 324x10240 bf16 product, variants of common.cl's mv_xmx_bf16. See README.md.
engine_add_kernel_module(hc_down_dpas SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl)
foreach(depth 1 2 4)
  engine_add_kernel_module(hc_down_v1_p${depth} SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl
                           OPTIONS -DHC_PIPE=${depth})
endforeach()
engine_add_kernel_module(hc_down_v3 SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl)
engine_add_kernel_module(hc_down_v4_seq SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl
                         OPTIONS -DHC_RED_MODE=1)
engine_add_kernel_module(hc_down_v4_tree SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl
                         OPTIONS -DHC_RED_MODE=2)
engine_add_kernel_module(hc_down_v4_quad SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl
                         OPTIONS -DHC_RED_MODE=3)
engine_add_kernel_module(hc_down_v4_8x8 SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl
                         OPTIONS -DHC_RED_MODE=4)
engine_add_kernel_module(hc_down_v5 SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl)
engine_add_kernel_module(hc_down_reduce SOURCE experiments/alchemist/hc-down-scalar/hc_down_scalar.cl)
engine_add_kernel_module(hc_down_ks SOURCE experiments/alchemist/hc-down-scalar/hc_down_ks.cl)
# The fork's BF16 products and hc_up_mix (kernels/models/qwen4exp/alchemist), under this experiment's names.
engine_add_kernel_module(hc_hpg_probe SOURCE kernels/models/qwen4exp/alchemist/bf16_hpg.cl)
engine_add_kernel_module(hc_up_hpg_probe SOURCE kernels/models/qwen4exp/alchemist/hc_up_mix_hpg.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
