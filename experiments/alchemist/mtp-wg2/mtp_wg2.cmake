# Experiment: matvec.cl's MTP expert products with two sub-groups a work-group. See README.md.
foreach(lanes 16 4)
  engine_add_kernel_module(matvec_iq4_nl_l${lanes}_wg2 SOURCE kernels/quant/matvec.cl
                           OPTIONS -DQTYPE=QT_IQ4_NL -DLANES=${lanes} -DWG_SG=2
                                   -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
