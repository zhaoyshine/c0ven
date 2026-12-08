# Experiment: MAXT=1 matvec modules for the dense weights' types. See README.md.
foreach(type Q4_K Q5_K Q6_K IQ4_XS)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(matvec_${lower}_l8_maxt1 SOURCE kernels/quant/matvec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=8 -DMAXT=1 -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
foreach(type IQ4_NL Q8_0)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(matvec_${lower}_l4_maxt1 SOURCE kernels/quant/matvec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=4 -DMAXT=1 -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
