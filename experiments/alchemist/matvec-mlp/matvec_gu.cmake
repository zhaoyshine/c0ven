# The fused shared-expert gate+up product, one module per dense weight type the shared expert takes.
foreach(type Q3_K Q4_K Q5_K Q6_K IQ4_XS)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(matvec_${lower}_l8_gu SOURCE kernels/models/qwen4exp/alchemist/matvec_gu.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=8 -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
