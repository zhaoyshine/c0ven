# mv_xmx_bf16 on weights packed [ceil(N/8)][K/16][8][16]: an experiment's module, not a build target of the branch.
engine_add_kernel_module(mv_bf16_pack SOURCE experiments/alchemist/bf16-small-pack/bf16_small_pack.cl)
