
#include "client.cuh"
#include <cassert>
#include <cstring>
__global__ void delayed(double *out,double value,unsigned long long cycles) {
    const auto start=clock64(); while(clock64()-start<cycles) {}
    out[0]=value;
}
__global__ void delayed_read(const double *input,double *out,unsigned long long cycles) {
    const auto start=clock64(); while(clock64()-start<cycles) {}
    out[0]=input[0];
}
struct Fixture {
    fort_scope_t context=0; fort_buffer_t a=0,x=0;
    double host_a[8]{},*host_x=nullptr,*pa=nullptr,*px=nullptr;
    cudaStream_t stream=nullptr; cudaEvent_t marker=nullptr; int previous=0;
    unsigned long long cycles=0;
    Fixture() {
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&host_x),8*sizeof(double),cudaHostAllocDefault));
        for(int i=0;i<8;++i) host_x[i]=10+i;
        check(fort_scope_create(0,&context));
        size_t extents[1]={8}; int64_t bounds[1]={-4};
        fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,host_a,extents,bounds,1};
        check(fort_scope_register(context,1,1,&layout,1,&a));
        layout.host=host_x; check(fort_scope_register(context,2,1,&layout,1,&x));
        void *raw=nullptr; check(fort_scope_gpu_enter(context,&previous,&raw)); stream=static_cast<cudaStream_t>(raw);
        int khz=0; check_cuda(cudaDeviceGetAttribute(&khz,cudaDevAttrClockRate,0)); cycles=static_cast<unsigned long long>(khz)*40;
        check_cuda(cudaEventCreateWithFlags(&marker,cudaEventDisableTiming));
    }
    fort_scope_stats_v2 stats() { return read_stats(context); }
    int observe_all() { const fort_buffer_t handles[2]={a,x}; return fort_scope_observe_v1(context,handles,2); }
    void start_delay() {
        auto write=overwrite_all(); check(begin_access(context,a,&write,reinterpret_cast<void **>(&pa)));
        delayed<<<1,1,0,stream>>>(pa,1,cycles); check_cuda(cudaGetLastError());
        check(fort_scope_note_launch(context)); check(fort_scope_device_end(context,a));
    }
    void mark() { check_cuda(cudaEventRecord(marker,stream)); }
    void pending() { assert(cudaEventQuery(marker)==cudaErrorNotReady); }
    void close() {
        check(fort_scope_gpu_leave(context,previous)); check(fort_scope_close(context));
        check_cuda(cudaEventDestroy(marker)); check_cuda(cudaFreeHost(host_x));
    }
};
int main(int argc,char **argv) {
    assert(argc==2); const char *mode=argv[1];
    if(!std::strcmp(mode,"host_only")) {
        fort_scope_t c=0; fort_buffer_t b=0; double host[8]{};
        size_t extent[1]={8}; int64_t lower[1]={0}; fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,host,extent,lower,1};
        check(fort_scope_create(0,&c)); check(fort_scope_register(c,1,1,&layout,1,&b));
        for(int i=0;i<5;++i) { auto read=read_all(); check(begin_access(c,b,&read)); check(fort_scope_host_end(c,b)); }
        fort_scope_stats_v2 s{}; check(fort_scope_stats_get_v2(c,&s));
        assert(!s.created_events && !s.event_records && !s.event_waits && !s.stream_waits && s.independent_host_tasks==5);
        check(fort_scope_close(c)); return 0;
    }
    if (!has_device()) return 77;
    if(!std::strcmp(mode,"restore")) {
        int count=0, device=-1, previous=-1;
        check_cuda(cudaGetDeviceCount(&count));
        const int caller=count-1;
        check_cuda(cudaSetDevice(caller));
        size_t budget=0;
        check(fort_scope_device_budget_default_v1(0,&budget));
        check_cuda(cudaGetDevice(&device)); assert(device==caller);
        fort_scope_t context=0; void *stream=nullptr;
        check(fort_scope_create(0,&context));
        check(fort_scope_gpu_enter(context,&previous,&stream));
        check_cuda(cudaGetDevice(&device)); assert(previous==caller && device==0 && stream);
        assert(fort_scope_execution_error(context,"failed")==FORT_SCOPE_EXECUTION);
        check(fort_scope_gpu_leave(context,previous));
        check_cuda(cudaGetDevice(&device)); assert(device==caller);
        check(fort_scope_dispose_v1(context));
        check_cuda(cudaGetDevice(&device)); assert(device==caller);
        return 0;
    }
    Fixture f;
    if(!std::strcmp(mode,"exhaustion")) {
        setenv("FORT_SCOPE_TEST_FAIL_EVENT","1",1);
        auto read=read_all();
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x));
        assert(f.stats().stream_waits==1);
        f.start_delay();
        check(begin_access(f.context,f.a,&read));
        assert(f.host_a[0]==1);
        check(fort_scope_host_end(f.context,f.a));
        const auto stats=f.stats();
        assert(stats.stream_waits==2 && !stats.event_records);
    } else if(!std::strcmp(mode,"independent")) {
        f.start_delay(); f.mark(); const auto before=f.stats().waits;
        auto access=read_all(); access.flags|=FORT_SCOPE_WRITE_ALL;
        check(begin_access(f.context,f.x,&access));
        f.host_x[0]=99; check(fort_scope_host_end(f.context,f.x));
        const auto after=f.stats();
        assert(after.waits==before); f.pending();
        assert(after.independent_host_tasks==1);
    } else if(!std::strcmp(mode,"overlap")) {
        f.start_delay();
        auto read=read_all(),write=overwrite_all();
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(begin_access(f.context,f.a,&write,reinterpret_cast<void **>(&f.pa)));
        delayed_read<<<1,1,0,f.stream>>>(f.px,f.pa,2*f.cycles); check_cuda(cudaGetLastError());
        check(fort_scope_note_launch(f.context));
        check(fort_scope_device_end(f.context,f.x)); check(fort_scope_device_end(f.context,f.a));
        f.mark(); const auto before=f.stats().waits;
        check(begin_access(f.context,f.x,&write));
        assert(f.stats().waits==before+1); f.pending();
        f.host_x[0]=99; check(fort_scope_host_end(f.context,f.x));
        check(fort_scope_observe_v1(f.context,&f.a,1));
        assert(f.host_a[0]==10); // The host edit followed the pending DMA read.
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x)); check(fort_scope_wait(f.context));
        double copied=0; check_cuda(cudaMemcpy(&copied,f.px,sizeof(double),cudaMemcpyDeviceToHost)); assert(copied==99);
    } else if(!std::strcmp(mode,"disjoint") || !std::strcmp(mode,"read_mirror")) {
        f.start_delay();
        size_t lo[1]={2},hi[1]={6}; fort_scope_section middle{lo,hi};
        fort_scope_access reads{0,1,&middle,0,nullptr,0,nullptr};
        check(begin_access(f.context,f.x,&reads,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x)); f.mark();
        const auto before=f.stats();
        if(!std::strcmp(mode,"disjoint")) {
            size_t first_lo[1]={0},first_hi[1]={2}; fort_scope_section first{first_lo,first_hi};
            fort_scope_access writes{0,0,nullptr,1,&first,1,&first};
            check(begin_access(f.context,f.x,&writes));
            f.host_x[0]=99; f.host_x[1]=98;
        } else { auto all=read_all(); check(begin_access(f.context,f.x,&all)); }
        check(fort_scope_host_end(f.context,f.x));
        assert(f.stats().waits==before.waits); f.pending();
        check(fort_scope_wait(f.context));
        check(begin_access(f.context,f.x,&reads,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x)); assert(f.stats().uploads==before.uploads);
        double copied=0; check_cuda(cudaMemcpy(&copied,f.px+2,sizeof(double),cudaMemcpyDeviceToHost)); assert(copied==12);
    } else if(!std::strcmp(mode,"downloads")) {
        auto write=overwrite_all();
        fort_scope_plan_binding bindings[2]={{f.a,write},{f.x,write}}; void *pointers[2]{};
        check(fort_scope_access_begin_v1(f.context,bindings,2,1,pointers));
        delayed<<<1,1,0,f.stream>>>(static_cast<double *>(pointers[0]),11,f.cycles);
        delayed<<<1,1,0,f.stream>>>(static_cast<double *>(pointers[1]),22,0); check_cuda(cudaGetLastError());
        check(fort_scope_note_launch(f.context)); check(fort_scope_note_launch(f.context));
        check(fort_scope_device_end(f.context,f.a)); check(fort_scope_device_end(f.context,f.x));
        const auto before=f.stats();
        auto read=read_all(); bindings[0].access=bindings[1].access=read;
        check(fort_scope_access_begin_v1(f.context,bindings,2,0,nullptr));
        assert(f.host_a[0]==11 && f.host_x[0]==22);
        const auto after=f.stats();
        assert(after.event_records==before.event_records+1);
        // A pageable download may already have completed before the runtime
        // queries its event. Both outcomes share the one recorded fence.
        assert(after.event_waits>=before.event_waits);
        assert(after.event_waits<=before.event_waits+1);
        assert(after.stream_waits==before.stream_waits);
        check(fort_scope_host_end(f.context,f.a)); check(fort_scope_host_end(f.context,f.x));
    } else if(!std::strcmp(mode,"failed_download")) {
        // The download of x queues behind the delay and the marker, and the copy of a after it fails.
        f.start_delay();
        auto read=read_all(),write=overwrite_all();
        check(begin_access(f.context,f.x,&write,reinterpret_cast<void **>(&f.px)));
        delayed<<<1,1,0,f.stream>>>(f.px,22,0); check_cuda(cudaGetLastError());
        check(fort_scope_note_launch(f.context)); check(fort_scope_device_end(f.context,f.x));
        f.mark(); const auto before=f.stats();
        char copies[32]; std::snprintf(copies,sizeof copies,"%llu",
                                       static_cast<unsigned long long>(before.uploads+before.downloads+1));
        setenv("FORT_SCOPE_TEST_FAIL_COPY_AFTER",copies,1);
        fort_scope_plan_binding bindings[2]={{f.x,read},{f.a,read}};
        assert(fort_scope_access_begin_v1(f.context,bindings,2,0,nullptr)==FORT_SCOPE_RESOURCE);
        unsetenv("FORT_SCOPE_TEST_FAIL_COPY_AFTER");
        assert(f.stats().downloads==before.downloads+1);
        check(begin_access(f.context,f.x,&write));
        // The overwrite is granted only after everything queued ahead of the download has run.
        assert(cudaEventQuery(f.marker)==cudaSuccess);
        assert(f.host_x[0]==22);
        f.host_x[0]=99; check(fort_scope_host_end(f.context,f.x));
        check(fort_scope_wait(f.context)); assert(f.host_x[0]==99);
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x)); check(fort_scope_wait(f.context));
        double copied=0; check_cuda(cudaMemcpy(&copied,f.px,sizeof(double),cudaMemcpyDeviceToHost)); assert(copied==99);
    } else if(!std::strcmp(mode,"observe_all")) {
        auto read=read_all();
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x));
        f.start_delay();
        const auto before=f.stats();
        check(f.observe_all());
        assert(f.host_a[0]==1 && f.host_x[0]==10);
        const auto observed=f.stats();
        assert(observed.downloads==before.downloads+1);
        check(begin_access(f.context,f.a,&read,reinterpret_cast<void **>(&f.pa)));
        check(fort_scope_device_end(f.context,f.a));
        check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
        check(fort_scope_device_end(f.context,f.x));
        check(f.observe_all());
        const auto after=f.stats();
        assert(after.uploads==before.uploads && after.downloads==observed.downloads);
        assert(after.allocations==before.allocations);
    } else if(!std::strcmp(mode,"reuse")) {
        auto read=read_all(),write=overwrite_all();
        for(int round=0;round<3;++round) {
            check(begin_access(f.context,f.x,&read,reinterpret_cast<void **>(&f.px)));
            check(fort_scope_device_end(f.context,f.x)); check(fort_scope_wait(f.context));
            check(begin_access(f.context,f.x,&write)); f.host_x[0]=round;
            check(fort_scope_host_end(f.context,f.x));
        }
        const auto s=f.stats(); assert(s.event_records==3 && s.created_events==1 && s.reused_events==2);
    } else return 2;
    f.close(); std::puts("dependent host completion accepted");
}
