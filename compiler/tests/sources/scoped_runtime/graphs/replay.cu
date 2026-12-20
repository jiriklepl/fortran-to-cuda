#include "fixture.cuh"
__global__ void alternate(const double *b,double *out,int n,int first,int last,double factor) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && i>=first && i<last) out[i]=factor*b[i]+1;
}
// Spin until the host releases the launch, for about a second at most, and count the release.
__global__ void hold(const volatile int *release,int *released) {
    const long long start=clock64();
    while(!*release && clock64()-start<2000000000LL) {}
    if(*release) ++*released;
}
int main(int argc,char **argv) {
    assert(argc==2); const char *mode=argv[1];
    if(!std::strcmp(mode,"no_device")) {
        fort_scope_t c=0; check(fort_scope_create(0,&c));
        check(fort_scope_graph_flush_v1(c));
        check(fort_scope_observe_v1(c,nullptr,0));
        fort_scope_stats_v2 stats{}; check(fort_scope_stats_get_v2(c,&stats));
        assert(!stats.creations && !stats.graph_submissions); check(fort_scope_close(c)); return 0;
    }
    if (!has_device()) return 77;
    const bool partial=!std::strcmp(mode,"partial");
    Fixture f(partial);
    if(!std::strcmp(mode,"long_group")) {
        std::vector<fort_scope_graph_task_v1> tasks(40,f.tasks[0]); tasks.push_back(f.tasks[1]);
        check(f.submit(tasks.data(),tasks.size()));
        f.add=4; f.factor=5;
        check(f.submit(tasks.data(),tasks.size()));
        check(f.submit(tasks.data(),tasks.size()));
        f.observe(f.out);
        for(int i=0;i<8;++i) assert(f.host_out[i]==5*(i+4));
        // The queue owns the argument values: an unchanged replay updates no node.
        const auto stats=f.stats();
        assert(stats.creations==1 && stats.replays==1 && stats.logical_kernels==82 && stats.parameter_updates==0);
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"invalid")) {
        auto first=f.tasks[0]; f.tasks[0]=f.tasks[1]; f.tasks[1]=first;
        assert(f.submit(f.tasks,2)==FORT_SCOPE_UNINITIALIZED);
        const auto stats=f.stats();
        assert(!stats.creations && !stats.upload_bytes);
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"create_failure")) {
        f.run(); f.rebind(); // First reach is direct; a failed second-reach creation launches directly.
        setenv("FORT_SCOPE_TEST_FAIL_GRAPH_CREATE","1",1);
        f.run();
        unsetenv("FORT_SCOPE_TEST_FAIL_GRAPH_CREATE");
        const auto stats=f.stats();
        assert(!stats.creations && !stats.graph_submissions && stats.launches==4);
        f.run(); f.observe(f.other);
        for(int i=0;i<8;++i) assert(f.host_other[i]==3*(i+2));
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"direct_failure")) {
        f.tasks[1].kernel.block[0]=2048; // Valid descriptor, invalid hardware launch.
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        (void)cudaGetLastError();
        assert(cudaDeviceSynchronize()==cudaSuccess);
        double prefix[8]{};
        assert(cudaMemcpy(prefix,f.pb,sizeof(prefix),cudaMemcpyDeviceToHost)==cudaSuccess);
        for(int i=0;i<8;++i) assert(prefix[i]==i+2); // First launch executed exactly once.
        assert(fort_scope_close(f.context)==FORT_SCOPE_EXECUTION);
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        check(fort_scope_dispose_v1(f.context));
        return 0;
    }
    f.run();
    const auto first_run=f.stats();
    assert(!first_run.creations && !first_run.graph_submissions && first_run.launches==2);
    assert(first_run.upload_bytes==(partial?4u:8u)*sizeof(double));
    assert(!first_run.download_bytes);
    if(!std::strcmp(mode,"one_shot")) {
        f.observe(f.out);
        for(int i=0;i<8;++i) assert(f.host_out[i]==3*(i+2));
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"forget")) {
        check(fort_scope_forget_definition(f.context,f.b));
        const auto after=f.stats();
        assert(after.download_bytes==first_run.download_bytes && after.waits==first_run.waits);
        auto read = read_all();
        assert(begin_access(f.context,f.b,&read)==FORT_SCOPE_UNINITIALIZED);
        check(fort_scope_close(f.context));
        for(int i=0;i<8;++i) {
            assert(f.host_b[i]==i+2);
            assert(f.host_out[i]==3*(i+2));
        }
        return 0;
    }
    if(!std::strcmp(mode,"capacity")) {
        // Two sequences in turn in a cache of one (FORT_SCOPE_GRAPH_CACHE=1): each comes back to no graph of
        // its own, and is built again.
        for(int round=0;round<3;++round) {
            check(f.submit(f.tasks,1)); check(f.submit(f.tasks,1));
            check(f.submit(f.tasks,2)); check(f.submit(f.tasks,2));
        }
        const auto graphs=f.stats();
        assert(graphs.creations==6 && graphs.live_graphs==1);
        check(fort_scope_close(f.context));
        return 0;
    }
    if(!std::strcmp(mode,"launch_failure")) {
        setenv("FORT_SCOPE_TEST_FAIL_GRAPH_LAUNCH","1",1);
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        unsetenv("FORT_SCOPE_TEST_FAIL_GRAPH_LAUNCH");
        assert(fort_scope_close(f.context)==FORT_SCOPE_EXECUTION);
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        // Disposed of, the failed context frees what it kept, and its handle is stale.
        assert(fort_scope_dispose_v1(f.context)==FORT_SCOPE_OK);
        assert(fort_scope_close(f.context)==FORT_SCOPE_STALE);
        assert(fort_scope_dispose_v1(f.context)==FORT_SCOPE_STALE);
        return 0;
    }
    f.run(); // Second reach constructs; subsequent matching reach replays.
    const auto second_run=f.stats();
    assert(second_run.creations==1 && second_run.graph_submissions==1 && second_run.launches==4);
    if(!std::strcmp(mode,"evict_in_flight")) {
        void *memory=nullptr; check(cudaHostAlloc(&memory,2*sizeof(int),cudaHostAllocMapped));
        auto *flags=static_cast<volatile int *>(memory); flags[0]=flags[1]=0;
        void *device=nullptr; check(cudaHostGetDevicePointer(&device,memory,0));
        int *release=static_cast<int *>(device),*released=release+1;
        void *hold_args[2]={&release,&released};
        const fort_scope_graph_task_v1 held{{1,0,reinterpret_cast<const void *>(hold),{1,1,1},{1,1,1},0,hold_args,2},
                                            nullptr,0};
        // In a cache of two (FORT_SCOPE_GRAPH_CACHE=2), the graph of both tasks replays behind a held launch.
        check(f.submit(&held,1,99));
        f.add=4; f.factor=5; f.run();
        // The held launch is reached again, so the producer alone evicts the graph of both tasks.
        check(f.submit(&held,1,99));
        check(f.submit(f.tasks,1));
        const auto stats=f.stats();
        assert(stats.destructions==1 && stats.live_graphs==1);
        // Only now are both held launches released, and neither ran out of time.
        flags[0]=1;
        f.observe(f.out);
        assert(flags[1]==2);
        for(int i=0;i<8;++i) assert(f.host_out[i]==5*(i+4));
        check(fort_scope_close(f.context)); check(cudaFreeHost(memory));
        return 0;
    }
    if(!std::strcmp(mode,"create_failure_after_eviction")) {
        // In a cache of one (FORT_SCOPE_GRAPH_CACHE=1), the producer alone evicts the graph of both tasks.
        f.add=4; check(f.submit(f.tasks,1));
        const auto evicted=f.stats();
        assert(!evicted.live_graphs && evicted.destructions==1);
        // Its own graph fails to be built, and it runs directly.
        setenv("FORT_SCOPE_TEST_FAIL_GRAPH_CREATE","1",1);
        f.add=5; check(f.submit(f.tasks,1));
        unsetenv("FORT_SCOPE_TEST_FAIL_GRAPH_CREATE");
        const auto fallback=f.stats();
        assert(fallback.graph_resource_fallbacks==1 && fallback.creations==1);
        f.observe(f.b);
        for(int i=0;i<8;++i) assert(f.host_b[i]==i+5);
        // The context keeps working: the next reach builds the graph.
        f.add=6; check(f.submit(f.tasks,1));
        const auto rebuilt=f.stats();
        assert(rebuilt.creations==2 && rebuilt.live_graphs==1);
        f.observe(f.b);
        for(int i=0;i<8;++i) assert(f.host_b[i]==i+6);
        check(fort_scope_close(f.context));
        return 0;
    }
    if(!std::strcmp(mode,"update_failure")) {
        // A failed parameter update launches directly and installs nothing.
        f.add=7;
        setenv("FORT_SCOPE_TEST_FAIL_GRAPH_UPDATE","1",1);
        f.run();
        unsetenv("FORT_SCOPE_TEST_FAIL_GRAPH_UPDATE");
        const auto stats=f.stats();
        assert(stats.graph_submissions==1 && !stats.parameter_updates && stats.launches==6);
    }
    if(!std::strcmp(mode,"rebind")) f.rebind();
    if(!std::strcmp(mode,"topology")) f.tasks[1].kernel.function=reinterpret_cast<const void *>(alternate);
    f.add=4; f.factor=5;
    f.tasks[0].kernel.grid[0]=2; f.tasks[1].kernel.block[0]=64;
    f.run();
    if(!std::strcmp(mode,"topology")) f.run(); // New topology also warms directly once.
    // Changing argument storage after submission must not change enqueued work.
    f.add=f.factor=999;
    f.observe(f.other?f.other:f.out);
    auto *result=f.other?f.host_other:f.host_out;
    for(int i=0;i<8;++i) {
        const double expected=(i>=f.first && i<f.last)?5*(i+4)+(!std::strcmp(mode,"topology")?1:0):0;
        assert(result[i]==expected);
    }
    const auto graph=f.stats();
    assert(graph.graph_submissions==2 && graph.logical_kernels==4);
    assert(graph.launches==(!std::strcmp(mode,"topology") || !std::strcmp(mode,"update_failure")?8u:6u));
    if(!std::strcmp(mode,"topology")) assert(graph.creations==2 && graph.rebuilds==1 && graph.destructions==1);
    else assert(graph.creations==1 && graph.replays==1 && graph.parameter_updates==2);
    if(partial) {
        auto read = read_all();
        assert(begin_access(f.context,f.out,&read)==FORT_SCOPE_UNINITIALIZED);
    }
    // Dead intermediate and old output need no publication at retirement.
    const auto before=f.stats().download_bytes;
    check(fort_scope_retire_v1(f.context,f.b));
    assert(f.stats().download_bytes==before);
    check(fort_scope_close(f.context));
    std::puts("CUDA graph replay accepted");
}
