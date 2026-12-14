# Experiment: df_attn with a sub-group a cell, beside the upstream kernel. See README.md.
engine_add_kernel_module(qwen4exp_dfattn_sg
                         SOURCE experiments/alchemist/df-attn-sg/df_attn_sg.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
