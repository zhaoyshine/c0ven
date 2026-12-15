# Qwen4-35B-A3B kernels; each module binds this model's layout and tile sizes.
set(ENGINE_MODEL_HEADER_FAMILY qwen-family)
set(qwen4_sizes -I${CMAKE_SOURCE_DIR}/core/models/qwen4)
set(qwen4_router -DQ_EXPERTS=256 ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b SOURCE kernels/models/qwen4/layer.cl OPTIONS ${qwen4_router})
engine_add_kernel_module(qwen4_35b_r8 SOURCE kernels/models/qwen4/layer.cl OPTIONS ${qwen4_router} -DSTEP_ROWS=8)
engine_add_kernel_module(qwen4_35b_prompt SOURCE kernels/models/qwen4/prompt.cl OPTIONS ${qwen4_router})
engine_add_kernel_module(qwen4_35b_attn SOURCE kernels/models/qwen4/prompt_attn.cl
                         SOURCE_HPG kernels/models/qwen4/prompt_attn_hpg.cl
                         OPTIONS -cl-intel-256-GRF-per-thread ${qwen4_sizes} -I${CMAKE_SOURCE_DIR}/kernels/models/qwen4)
engine_add_kernel_module(qwen4_35b_gdn SOURCE kernels/models/qwen4/prompt_gdn.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_gdn_chunk SOURCE kernels/models/qwen4/prompt_gdn_chunk.cl
                         OPTIONS -cl-intel-256-GRF-per-thread ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_dflash SOURCE kernels/models/qwen4/dflash.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_vision SOURCE kernels/models/qwen4/vision.cl OPTIONS ${qwen4_sizes})
engine_add_kernel_module(qwen4_35b_vision_attn SOURCE kernels/models/qwen4/vision_attn.cl
                         SOURCE_HPG kernels/models/qwen4/vision_attn_hpg.cl
                         OPTIONS -cl-intel-256-GRF-per-thread ${qwen4_sizes})
