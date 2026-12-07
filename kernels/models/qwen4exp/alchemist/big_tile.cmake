# ALCHEMIST_PREF_ON's prompt products at a 128 x 128 work-group tile (kernels/gemm_big.cl) and their operands in the
# DPAS layout (kernels/pack.cl). The absent sources stand in for the chip families without 8-lane matrix units.
engine_add_kernel_module(gemm_big SOURCE kernels/models/qwen4exp/alchemist/gemm_big_absent.cl
                         SOURCE_HPG kernels/models/qwen4exp/alchemist/gemm_big.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_CURRENT_LIST_DIR})
engine_add_kernel_module(gemm_big_bf16 SOURCE kernels/models/qwen4exp/alchemist/gemm_big_absent.cl
                         SOURCE_HPG kernels/models/qwen4exp/alchemist/gemm_big.cl
                         OPTIONS -DBIG_BF16 -cl-intel-256-GRF-per-thread -I${CMAKE_CURRENT_LIST_DIR})
engine_add_kernel_module(pack SOURCE kernels/models/qwen4exp/alchemist/pack_absent.cl
                         SOURCE_HPG kernels/models/qwen4exp/alchemist/pack.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_CURRENT_LIST_DIR})
# The quantised weights' dequantisation into the packed layout, one module per type.
foreach(type ${ENGINE_QUANT_TYPES})
  string(TOLOWER ${type} lower)
  engine_add_kernel_module(qgemm_${lower}_p SOURCE kernels/models/qwen4exp/alchemist/dequant_f16_p_absent.cl
                           SOURCE_HPG kernels/models/qwen4exp/alchemist/dequant_f16_p.cl
                           OPTIONS -DQTYPE=QT_${type} -I${CMAKE_SOURCE_DIR}/kernels/quant)
endforeach()
