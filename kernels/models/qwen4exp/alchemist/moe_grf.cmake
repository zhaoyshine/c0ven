# ALCHEMIST_PREF_ON's decode expert products: the upstream moe_<type>_g<a> modules' source compiled for 256 GRF per
# thread, under the names moe_module() gives them when the switch is on. The upstream modules stay as they are.
foreach(type IQ2_S IQ3_XXS IQ3_S IQ4_XS IQ4_NL Q2_0 Q8_0 Q5_1 IQ2_XXS IQ2_XS IQ1_S IQ1_M Q2_K)
  string(TOLOWER ${type} lower)
  foreach(a 1 2 3 4 6 8)
    engine_add_kernel_module(moe_${lower}_g${a}_alch SOURCE kernels/quant/moe.cl
                             OPTIONS -DQTYPE=QT_${type} -DGROUP=${a} -cl-intel-256-GRF-per-thread
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
  endforeach()
endforeach()
engine_add_kernel_module(moe_iq4_xs_g2_limit10_alch SOURCE kernels/quant/moe.cl
                         OPTIONS -DQTYPE=QT_IQ4_XS -DGROUP=2 -DSWIGLU_LIMIT=10.0f -cl-intel-256-GRF-per-thread
                                 -I${CMAKE_SOURCE_DIR}/kernels/quant)
