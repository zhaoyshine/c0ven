# Archived experiment: layer kernel modules at 256 GRF per thread.
foreach(experts 512 256)
  if(experts EQUAL 512)
    set(suffix "")
  else()
    set(suffix "_e${experts}")
  endif()
  engine_add_kernel_module(qwen4exp${suffix}_grf SOURCE kernels/models/qwen4exp/layer.cl
                           OPTIONS -DQ_EXPERTS=${experts} -cl-intel-256-GRF-per-thread
                                   -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
  engine_add_kernel_module(qwen4exp${suffix}_grf_r8 SOURCE kernels/models/qwen4exp/layer.cl
                           OPTIONS -DQ_EXPERTS=${experts} -DSTEP_ROWS=8 -cl-intel-256-GRF-per-thread
                                   -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
endforeach()
