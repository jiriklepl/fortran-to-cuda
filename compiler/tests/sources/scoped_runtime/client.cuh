#pragma once

#include "scoped_runtime.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

inline void check(int status) {
    if (status) {
        std::fprintf(stderr, "status=%d: %s\n", status, fort_scope_error());
        std::abort();
    }
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

inline bool has_device() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

inline int begin_access(fort_scope_t context, fort_buffer_t buffer,
                        const fort_scope_access *access, void **device = nullptr) {
    const fort_scope_plan_binding binding{buffer, *access};
    return fort_scope_access_begin_v1(context, &binding, 1, device != nullptr, device);
}

inline fort_scope_stats_v2 read_stats(fort_scope_t context) {
    fort_scope_stats_v2 result{};
    check(fort_scope_stats_get_v2(context, &result));
    return result;
}

inline fort_scope_access read_all() {
    fort_scope_access access{};
    access.flags = FORT_SCOPE_READ_ALL;
    return access;
}

inline fort_scope_access overwrite_all() {
    fort_scope_access access{};
    access.flags = FORT_SCOPE_WRITE_ALL | FORT_SCOPE_OVERWRITE_ALL;
    return access;
}
