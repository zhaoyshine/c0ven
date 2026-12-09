# Experiment: dense quantised GEMV variants for the MLP's dense slices. See README.md.
set(MLP_CL experiments/alchemist/matvec-mlp/matvec_mlp.cl)
set(MLP_INC -I${CMAKE_SOURCE_DIR}/kernels/quant)

foreach(type Q4_K Q5_K Q6_K IQ4_XS)
  string(TOLOWER ${type} lower)
  set(lanes 8)
  foreach(v 1 2 3)
    engine_add_kernel_module(matvec_${lower}_l${lanes}_v${v} SOURCE ${MLP_CL}
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=${v} ${MLP_INC})
  endforeach()
  engine_add_kernel_module(matvec_${lower}_l${lanes}_v5 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=5 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_gu SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=6 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_wg2 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=2 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_wg8 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=8 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_x2 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=4 -DROW_WAVES=2 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_half SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=4 -DSG_ACTIVE=2 ${MLP_INC})
endforeach()

foreach(type IQ4_NL Q8_0)
  string(TOLOWER ${type} lower)
  set(lanes 4)
  foreach(v 1 2 3)
    engine_add_kernel_module(matvec_${lower}_l${lanes}_v${v} SOURCE ${MLP_CL}
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=${v} ${MLP_INC})
  endforeach()
  engine_add_kernel_module(matvec_${lower}_l${lanes}_v5 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=5 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_wg2 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=2 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_wg8 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=8 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_x2 SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=4 -DROW_WAVES=2 ${MLP_INC})
  engine_add_kernel_module(matvec_${lower}_l${lanes}_half SOURCE ${MLP_CL}
                           OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DVARIANT=4 -DWG_SG=4 -DSG_ACTIVE=2 ${MLP_INC})
endforeach()
