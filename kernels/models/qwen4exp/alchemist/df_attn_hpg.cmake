# ALCHEMIST_PREF_ON's df_attn: a sub-group a cell, the cell read in one block read (df_attn_hpg.cl).
engine_add_kernel_module(qwen4exp_dflash_alch
                         SOURCE kernels/models/qwen4exp/alchemist/df_attn_hpg.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
