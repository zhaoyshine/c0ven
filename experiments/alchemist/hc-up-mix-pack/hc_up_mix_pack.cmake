# hc_up_mix_xmx on weights packed [N/8][K/16][8][16]: an experiment's module, not a build target of the branch.
engine_add_kernel_module(qwen4exp_up_mix_pack SOURCE experiments/alchemist/hc-up-mix-pack/hc_up_mix_pack.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
