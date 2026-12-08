# Experiment: matvec.cl's matvec and matvec_ks with SG_SIZE 8, its own builtins.h and decode.h. See README.md.
foreach(type Q6_K IQ4_XS)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(matvec_${lower}_l8_hpgsg8
                           SOURCE experiments/alchemist/hpg-subgroup/hpg_subgroup.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=8
                                   -I${CMAKE_SOURCE_DIR}/experiments/alchemist/hpg-subgroup
                                   -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
