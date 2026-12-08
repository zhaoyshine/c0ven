# hc_up_mix_xmx at 16 values a work-group: an experiment's module, not a build target of the branch.
engine_add_kernel_module(qwen4exp_up_mix16 SOURCE experiments/alchemist/hc-up-mix16/hc_up_mix.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
