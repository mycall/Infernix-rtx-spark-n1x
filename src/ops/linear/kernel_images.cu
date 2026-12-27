#include "core/device.h"

#include <cuda_runtime.h>

namespace infernix::ops {
namespace {

__global__ void load_linear_image_kernel() {}

} // namespace

// Launched on the same stream as the main Ops image before the shared sync.
void load_linear_image() {
    load_linear_image_kernel<<<1, 1>>>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
