# ALCHEMIST_DEBUG's non-finite flags over the prompt path's exchange partials: one word per (layer, exchange, card), so a
# chunk names the first exchange that carried a NaN while the buffers themselves stay two deep.
engine_add_kernel_module(qwen4exp_nf_scan SOURCE kernels/models/qwen4exp/alchemist/nf_scan.cl)
