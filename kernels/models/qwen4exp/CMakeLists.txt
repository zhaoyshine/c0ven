# qwen4exp's kernel modules (ADR-0024 item 3), named qwen4exp*.
set(ENGINE_MODEL_HEADER_FAMILY qwen-family)

# The modules that route experts: one for each count a file can have, which core/models/qwen4exp/shape.cpp picks from
# (ADR-0063). The draft layer's checkpoint always has 512.
foreach(experts 512 256)
  if(experts EQUAL 512)
    set(suffix "")
  else()
    set(suffix "_e${experts}")
  endif()
  engine_add_kernel_module(qwen4exp${suffix} SOURCE kernels/models/qwen4exp/layer.cl
                           OPTIONS -DQ_EXPERTS=${experts} -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
  # The same for the decode steps of up to 8 rows (STEP_NARROW_ROWS, shared/step.h).
  engine_add_kernel_module(qwen4exp${suffix}_r8 SOURCE kernels/models/qwen4exp/layer.cl
                           OPTIONS -DQ_EXPERTS=${experts} -DSTEP_ROWS=8 -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
  engine_add_kernel_module(qwen4exp_prompt${suffix} SOURCE kernels/models/qwen4exp/prompt.cl
                           OPTIONS -DQ_EXPERTS=${experts} -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
endforeach()
# ALCHEMIST_PREF_ON's split of hc_combine_norm; neither kernel depends on Q_EXPERTS or STEP_ROWS.
engine_add_kernel_module(qwen4exp_hc_split SOURCE kernels/models/qwen4exp/alchemist/hc_split.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
# ALCHEMIST_PREF_ON's matvec_bf16 with one sub-group a work-group.
engine_add_kernel_module(qwen4exp_bf16_rows SOURCE kernels/models/qwen4exp/alchemist/bf16_row_tile.cl)
# ALCHEMIST_DEBUG's capture of the first bad mixer row.
engine_add_kernel_module(qwen4exp_capture SOURCE kernels/models/qwen4exp/alchemist/capture.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
# ALCHEMIST_PREF_ON's BF16 products and hc_up_mix, on sub-group block reads.
include(${CMAKE_CURRENT_LIST_DIR}/alchemist/bf16_hpg.cmake)
engine_add_kernel_module(qwen4exp_attn SOURCE kernels/models/qwen4exp/prompt_attn.cl
                         SOURCE_HPG kernels/models/qwen4exp/prompt_attn_hpg.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp
                                 -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4exp)
# ALCHEMIST_PREF_ON's p_attn_xmx, whose output DPAS accumulators start from a zero the compiler cannot fold.
engine_add_kernel_module(qwen4exp_attn_alc SOURCE kernels/models/qwen4exp/alchemist/p_attn_xmx_alc_absent.cl
                         SOURCE_HPG kernels/models/qwen4exp/alchemist/p_attn_xmx_alc.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp
                                 -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4exp)
engine_add_kernel_module(qwen4exp_gdn SOURCE kernels/models/qwen4exp/prompt_gdn.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
# The DFlash 2 drafter's kernels between its products (core/models/qwen4exp/dflash.cpp).
engine_add_kernel_module(qwen4exp_dflash SOURCE kernels/models/qwen4exp/dflash.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
# The image encoder's steps between its products (docs/spec/MODEL_VISION.md).
engine_add_kernel_module(qwen4exp_vision SOURCE kernels/models/qwen4exp/vision.cl
                         OPTIONS -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
engine_add_kernel_module(qwen4exp_vision_attn SOURCE kernels/models/qwen4exp/vision_attn.cl
                         SOURCE_HPG kernels/models/qwen4exp/vision_attn_hpg.cl
                         OPTIONS -cl-intel-256-GRF-per-thread -I${CMAKE_SOURCE_DIR}/core/models/qwen4exp)
