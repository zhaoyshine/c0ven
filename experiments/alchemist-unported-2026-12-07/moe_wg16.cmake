# Archived experiment: expert product modules with sixteen rows a work-group, at 256 GRF per thread.
foreach(type IQ3_S IQ4_NL)
  string(TOLOWER ${type} lower)
  foreach(a 1 2 3 4 6 8)
    engine_add_kernel_module(moe_${lower}_g${a}_wg16 SOURCE kernels/quant/moe.cl
                             OPTIONS -DQTYPE=QT_${type} -DGROUP=${a} -DMOE_WG_ROWS=16 -cl-intel-256-GRF-per-thread
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
  endforeach()
endforeach()
