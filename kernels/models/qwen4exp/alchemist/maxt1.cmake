# ALCHEMIST_PREF_ON's decode products of one row: the upstream matvec modules' source compiled with -DMAXT=1, under the
# names mv_maxt1_module() gives them. The upstream modules stay as they are. Each pair is one the IQ3_S file's dense
# weights take.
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
