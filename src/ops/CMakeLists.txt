# Compile policy is owned here; each semantic family explicitly contributes sources.
add_library(infernix_ops STATIC)
infernix_internal_includes(infernix_ops)
infernix_cuda_archive(infernix_ops)
target_link_libraries(infernix_ops PUBLIC infernix_core PRIVATE infernix_nvfp4_non_rdc)
if(INFERNIX_CUDA_LINEINFO)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/launcher/kernel_images.cu"
    PROPERTIES COMPILE_DEFINITIONS INFERNIX_CUDA_LINEINFO=1)
endif()

# Warp-specialized SM120 NVFP4 kernels use setmaxnreg to transfer registers from
# producer to consumer warpgroups. RDC makes ptxas discard that contract. These
# self-contained kernels therefore use a non-RDC archive and host launchers (and the
# f16-accumulate split-register launches).
add_library(infernix_nvfp4_non_rdc STATIC)
infernix_internal_includes(infernix_nvfp4_non_rdc)
infernix_cuda_non_rdc_archive(infernix_nvfp4_non_rdc)
target_link_libraries(infernix_nvfp4_non_rdc PRIVATE infernix_core infernix_cuda_runtime CUDA::cuda_driver)

include(basic_sources.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/candidate_selector/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/direction_cut/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_gating_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ggml/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/hyper_connection/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_topk/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/offloaded_sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ple/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/lora/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/loop/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/lossless/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/w4a4_sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/inkling2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/projection_fp32/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/resident_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rows/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/screened_head/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/speculative_tree/sources.cmake")

if(WIN32)
  # CUDA 13.5 on ARM64 exhausted the host commit limit linking the full Ops
  # image. Split the linear CUDA units as a group, keeping the VQ2 codebook
  # and all its device callers in the original image. Non-RDC units stay put.
  get_target_property(ops_sources infernix_ops SOURCES)
  set(linear_cuda_sources ${ops_sources})
  list(FILTER linear_cuda_sources INCLUDE REGEX "/linear/.*[.]cu$")
  list(REMOVE_ITEM ops_sources ${linear_cuda_sources})
  set_property(TARGET infernix_ops PROPERTY SOURCES "${ops_sources}")

  add_library(infernix_linear_cuda STATIC linear/kernel_images.cu ${linear_cuda_sources})
  infernix_internal_includes(infernix_linear_cuda)
  infernix_cuda_archive(infernix_linear_cuda)
  target_link_libraries(infernix_linear_cuda PRIVATE infernix_core)
  target_link_libraries(infernix_ops PRIVATE infernix_linear_cuda)
endif()
