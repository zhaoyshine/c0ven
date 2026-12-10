# ALCHEMIST_PREF_ON's dense decode products with decode_vec.h's wide reads and the row loops' early break, under the
# names mv_vec_module() gives them: matvec_<type>_l<lanes>_vec for the steps of up to 8 rows, _t16_vec past 8, and
# _maxt1_vec for the steps of one row. The upstream modules stay as they are. Each pair is one the IQ3_S file's dense
# weights take (model_impl.h:lanes_for).
set(_mvvec_incs -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4exp/alchemist -I${CMAKE_SOURCE_DIR}/kernels/quant)
foreach(pair Q4_K:8 Q5_K:8 Q6_K:8 IQ4_XS:8 IQ4_NL:4 Q8_0:4)
  string(REPLACE ":" ";" p ${pair})
  list(GET p 0 type)
  list(GET p 1 lanes)
  string(TOLOWER ${type} lower)
  foreach(maxt 8 16 1)
    set(suffix _vec)
    if(maxt EQUAL 16)
      set(suffix _t16_vec)
    elseif(maxt EQUAL 1)
      set(suffix _maxt1_vec)
    endif()
    engine_add_kernel_module(matvec_${lower}_l${lanes}${suffix} SOURCE kernels/models/qwen4exp/alchemist/matvec_vec.cl
                             OPTIONS -DQTYPE=QT_${type} -DLANES=${lanes} -DMAXT=${maxt} ${_mvvec_incs})
  endforeach()
endforeach()
unset(_mvvec_incs)
