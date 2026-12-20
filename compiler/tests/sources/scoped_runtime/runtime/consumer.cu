
#include "scoped_runtime.h"
#include <cuda_runtime.h>
namespace {
__global__ void kernel(const double *a, const double *b, double *out) {
    const int i=threadIdx.x;
    if (i<8) out[i]=a[i]+b[i];
}
}
extern "C" int consumer(fort_scope_t context, fort_buffer_t a, fort_buffer_t b, fort_buffer_t output) {
    fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
    fort_scope_access write{}; write.flags=FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL;
    void *pa=nullptr, *pb=nullptr, *po=nullptr, *stream=nullptr;
    int previous=0, status=0;
    if ((status=fort_scope_device_begin(context,a,&read,&pa))) return status;
    if ((status=fort_scope_device_begin(context,b,&read,&pb))) return status;
    if ((status=fort_scope_device_begin(context,output,&write,&po))) return status;
    if ((status=fort_scope_gpu_enter(context,&previous,&stream))) return status;
    kernel<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(pa),static_cast<double *>(pb),static_cast<double *>(po));
    if (cudaGetLastError()!=cudaSuccess) return FORT_SCOPE_EXECUTION;
    if ((status=fort_scope_note_launch(context))) return status;
    if ((status=fort_scope_device_end(context,a))) return status;
    if ((status=fort_scope_device_end(context,b))) return status;
    if ((status=fort_scope_device_end(context,output))) return status;
    return fort_scope_gpu_leave(context,previous);
}
