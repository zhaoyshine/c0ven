# decode-vec's modules: the six weight-type and lanes pairs the IQ3_S file's dense products take, each built at MAXT=8
# and MAXT=1 from matvec_vec.cl (decode_vec.h's vector reads and the row loops' early break). An experiment's build
# target, not a module the engine names; decode_vec_test.cpp compares them with the upstream ones.
# See experiments/alchemist/decode-vec/README.md.
foreach(type Q4_K Q5_K Q6_K IQ4_XS)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(exp_mvvec_${lower}_l8 SOURCE experiments/alchemist/decode-vec/matvec_vec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=8 -DMAXT=8
                           -I${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec -I${CMAKE_SOURCE_DIR}/kernels/quant)
  engine_add_kernel_module(exp_mvvec_${lower}_l8_maxt1 SOURCE experiments/alchemist/decode-vec/matvec_vec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=8 -DMAXT=1
                           -I${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
foreach(type IQ4_NL Q8_0)
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(exp_mvvec_${lower}_l4 SOURCE experiments/alchemist/decode-vec/matvec_vec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=4 -DMAXT=8
                           -I${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec -I${CMAKE_SOURCE_DIR}/kernels/quant)
  engine_add_kernel_module(exp_mvvec_${lower}_l4_maxt1 SOURCE experiments/alchemist/decode-vec/matvec_vec.cl
                           OPTIONS -DQTYPE=QT_${type} -DLANES=4 -DMAXT=1
                           -I${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
