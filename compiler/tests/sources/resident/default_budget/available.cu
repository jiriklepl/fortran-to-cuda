
#include <cuda_runtime.h>
extern "C" int available() {
    int n=0; return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}
extern "C" long long free_now() {
    size_t free_bytes=0,total=0;
    return cudaMemGetInfo(&free_bytes,&total)==cudaSuccess ? static_cast<long long>(free_bytes) : -1;
}
