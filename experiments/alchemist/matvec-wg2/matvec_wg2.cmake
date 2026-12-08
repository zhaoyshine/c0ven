# Archived experiment: matvec modules with two sub-groups a work-group. See README.md.
foreach(type IQ3_S IQ4_XS)
  string(TOLOWER ${type} lower)
  foreach(lanes 16 4)
    engine_add_kernel_module(matvec_${lower}_l${lanes}_alch SOURCE kernels/quant/matvec.cl
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DWG_SG=2
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
    engine_add_kernel_module(matvec_${lower}_l${lanes}_t16_alch SOURCE kernels/quant/matvec.cl
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DMAXT=16 -DWG_SG=2
                                     -I${CMAKE_SOURCE_DIR}/kernels/quant)
  endforeach()
endforeach()
