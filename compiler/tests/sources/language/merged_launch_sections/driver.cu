
#include "scoped_runtime.h"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
extern "C" int ENTRY(fort_scope_t,int,fort_buffer_t,fort_buffer_t,const int*);
void check(int status) {
    if(status) { std::fprintf(stderr,"status=%d: %s\n",status,fort_scope_error()); std::abort(); }
}
int main() {
    int count=0; if(cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    double u[12],x[12];
    for(int i=0;i<12;++i) { u[i]=-1; x[i]=i+1; }
    size_t extent[1]={12}; int64_t lower[1]={1};
    fort_scope_t context=0; fort_buffer_t handles[2]{};
    check(fort_scope_create(0,&context));
    double *values[2]={u,x};
    for(int i=0;i<2;++i) {
        fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,values[i],extent,lower,1};
        check(fort_scope_register(context,i+1,1,&layout,1,&handles[i]));
    }
    fort_scope_graph_queue_stats_v1 queued{};
    // The sections [1,3] and [9,10] are apart: one launch runs both regions.
    int n=10;
    check(ENTRY(context,1,handles[0],handles[1],&n));
    check(fort_scope_graph_queue_stats_get_v1(context,&queued));
    assert(queued.accepted_tasks==1);
    check(fort_scope_observe_v1(context,&handles[0],1));
    for(int i=0;i<12;++i) assert(u[i]==(i<3 ? x[i] : i==8 || i==9 ? 2*x[i] : -1));
    // The sections [1,3] and [3,4] meet: the regions run one after the other, and the second one's value stays.
    n=4;
    check(ENTRY(context,1,handles[0],handles[1],&n));
    check(fort_scope_graph_queue_stats_get_v1(context,&queued));
    assert(queued.accepted_tasks==3);
    check(fort_scope_observe_v1(context,&handles[0],1));
    for(int i=0;i<12;++i) assert(u[i]==(i<2 ? x[i] : i==2 || i==3 || i==8 || i==9 ? 2*x[i] : -1));
    check(fort_scope_close(context));
    return 0;
}
