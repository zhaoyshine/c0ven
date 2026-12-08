# Experiment: qwen4exp_gdn_occ, hc_norm_next and gdn_recur split across work-groups. See README.md.
engine_add_kernel_module(qwen4exp_gdn_occ SOURCE experiments/alchemist/gdn-occupancy/gdn_occupancy.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
