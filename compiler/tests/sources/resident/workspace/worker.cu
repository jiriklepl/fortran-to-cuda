
#include "scoped_runtime.h"
#include <cuda_runtime.h>
extern "C" int available() {
    int n=0; return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}
__global__ void fill(double *a, size_t n, double value) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) a[i]=value;
}
__global__ void consume(const double *a, double *b, size_t n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) b[i]+=a[i];
}
int worker(void *user,const fort_scope_external_view_v1 *v,size_t n,void *stream,int *started) {
    *started=0;
    if(n!=2 || v[0].bytes!=v[1].bytes) return FORT_SCOPE_ARGUMENT;
    *started=1;
    fill<<<17,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(v[0].device),v[0].bytes/8,*static_cast<double *>(user));
    if(cudaGetLastError()!=cudaSuccess) return FORT_SCOPE_EXECUTION;
    consume<<<17,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(v[0].device),static_cast<double *>(v[1].device),v[0].bytes/8);
    return cudaGetLastError()==cudaSuccess ? FORT_SCOPE_OK : FORT_SCOPE_EXECUTION;
}
extern "C" int enqueue(int64_t context,int64_t work,int64_t output,double value) {
    fort_scope_access overwrite{FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access update{FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_external_binding_v1 bindings[]={{work,FORT_SCOPE_REAL64,3,8,overwrite},{output,FORT_SCOPE_REAL64,3,8,update}};
    fort_scope_external_call_v1 call{1,0,bindings,2,0,0};
    fort_scope_external_report_v1 report{};
    return fort_scope_external_execute_v1(context,&call,worker,&value,&report);
}
__global__ void set(double *a, size_t n, double value) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) a[i]=value;
}
// Two kernels that the command queue holds back: one sets the work array to value, the other adds it to output.
extern "C" int enqueue_held(int64_t context,int64_t work,int64_t output,double value) {
    fort_buffer_t handles[2]={static_cast<fort_buffer_t>(work),static_cast<fort_buffer_t>(output)};
    void *devices[2]{};
    if(const int status=fort_scope_device_reserve_many_v1(context,handles,2,devices)) return status;
    fort_scope_layout layout{};
    if(const int status=fort_scope_layout_get(context,handles[0],&layout)) return status;
    size_t n=1;
    for(uint32_t i=0;i<layout.rank;++i) n*=layout.extents[i];
    fort_scope_access overwrite{FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access read{FORT_SCOPE_READ_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access update{FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_plan_binding setting[1]={{handles[0],overwrite}};
    fort_scope_plan_binding adding[2]={{handles[0],read},{handles[1],update}};
    void *set_arguments[3]={&devices[0],&n,&value};
    void *add_arguments[3]={&devices[0],&devices[1],&n};
    const size_t set_sizes[3]={sizeof(void *),sizeof(size_t),sizeof(double)};
    const size_t add_sizes[3]={sizeof(void *),sizeof(void *),sizeof(size_t)};
    const fort_scope_graph_task_v1 set_task{{1,0,reinterpret_cast<const void *>(set),{4,1,1},{128,1,1},0,set_arguments,3},setting,1};
    const fort_scope_graph_task_v1 add_task{{1,0,reinterpret_cast<const void *>(consume),{4,1,1},{128,1,1},0,add_arguments,3},adding,2};
    if(const int status=fort_scope_graph_enqueue_v1(context,31,&set_task,set_sizes)) return status;
    return fort_scope_graph_enqueue_v1(context,32,&add_task,add_sizes);
}
extern "C" int64_t held(int64_t context) {
    fort_scope_graph_queue_stats_v1 stats{};
    if(fort_scope_graph_queue_stats_get_v1(context,&stats)) return -1;
    return static_cast<int64_t>(stats.pending_tasks);
}
