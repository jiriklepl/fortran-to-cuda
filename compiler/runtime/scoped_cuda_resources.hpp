// The stream and memory pool of a context: created when the context first needs
// the device, destroyed when it closes. Callers own error classification and
// device selection.
#ifndef FORT_SCOPED_CUDA_RESOURCES_HPP
#define FORT_SCOPED_CUDA_RESOURCES_HPP
#include <cuda_runtime.h>
#include <cstdint>
namespace fort_scoped::cuda_resources {
// Freed pool memory up to this many bytes stays reserved for later allocations.
constexpr uint64_t retained_limit = 64ULL * 1024 * 1024;
struct Resources {
    cudaStream_t stream = nullptr;
    cudaMemPool_t pool = nullptr;
};
// A device without memory pools gets a stream only, and the context allocates synchronously.
inline cudaError_t create(int device, Resources &out) {
    auto status = cudaStreamCreateWithFlags(&out.stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return status;
    int supported = 0;
    status = cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device);
    if (status != cudaSuccess || !supported) return status;
    cudaMemPoolProps properties{};
    properties.allocType = cudaMemAllocationTypePinned;
    properties.location.type = cudaMemLocationTypeDevice;
    properties.location.id = device;
    status = cudaMemPoolCreate(&out.pool, &properties);
    if (status != cudaSuccess) return status;
    uint64_t threshold = retained_limit;
    return cudaMemPoolSetAttribute(out.pool, cudaMemPoolAttrReleaseThreshold, &threshold);
}
inline cudaError_t destroy(Resources &resources) {
    cudaError_t status = cudaSuccess;
    if (resources.pool) {
        status = cudaMemPoolDestroy(resources.pool);
        if (status == cudaSuccess) resources.pool = nullptr;
    }
    if (resources.stream) {
        const auto next = cudaStreamDestroy(resources.stream);
        if (status == cudaSuccess) status = next;
        if (next == cudaSuccess) resources.stream = nullptr;
    }
    return status;
}
} // namespace fort_scoped::cuda_resources
#endif
