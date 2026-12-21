#include "fixture.cuh"
__global__ void alternate(const double *b,double *out,int n,int first,int last,double factor) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && i>=first && i<last) out[i]=factor*b[i]+1;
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
        const auto stats=f.stats();
        assert(stats.direct_submissions==3 && stats.direct_kernels==123 && stats.accepted_tasks==123);
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"invalid")) {
        auto first=f.tasks[0]; f.tasks[0]=f.tasks[1]; f.tasks[1]=first;
        assert(f.submit(f.tasks,2)==FORT_SCOPE_UNINITIALIZED);
        const auto stats=f.stats();
        assert(!stats.creations && !stats.upload_bytes);
        check(fort_scope_close(f.context)); return 0;
    }
    if(!std::strcmp(mode,"direct_failure")) {
        // Valid descriptor, invalid hardware launch.
        f.tasks[1].kernel.block[0]=2048;
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        (void)cudaGetLastError();
        assert(cudaDeviceSynchronize()==cudaSuccess);
        double prefix[8]{};
        assert(cudaMemcpy(prefix,f.pb,sizeof(prefix),cudaMemcpyDeviceToHost)==cudaSuccess);
        for(int i=0;i<8;++i) assert(prefix[i]==i+2);
        assert(fort_scope_close(f.context)==FORT_SCOPE_EXECUTION);
        assert(f.submit(f.tasks,2)==FORT_SCOPE_EXECUTION);
        assert(f.stats().direct_kernels==1 && !f.stats().direct_submissions);
        check(fort_scope_dispose_v1(f.context));
        assert(fort_scope_close(f.context)==FORT_SCOPE_STALE);
        assert(fort_scope_dispose_v1(f.context)==FORT_SCOPE_STALE);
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
    f.run();
    if(!std::strcmp(mode,"rebind")) f.rebind();
    if(!std::strcmp(mode,"change_function")) f.tasks[1].kernel.function=reinterpret_cast<const void *>(alternate);
    f.add=4; f.factor=5;
    f.tasks[0].kernel.grid[0]=2; f.tasks[1].kernel.block[0]=64;
    f.run();
    // Changing argument storage after submission must not change enqueued work.
    f.add=f.factor=999;
    f.observe(f.other?f.other:f.out);
    auto *result=f.other?f.host_other:f.host_out;
    for(int i=0;i<8;++i) {
        const double expected=(i>=f.first && i<f.last)?5*(i+4)+(!std::strcmp(mode,"change_function")?1:0):0;
        assert(result[i]==expected);
    }
    const auto stats=f.stats();
    assert(stats.direct_submissions==3 && stats.queue_submissions==3);
    assert(stats.direct_kernels==6 && stats.launches==6 && stats.explicit_flushes==3);
    if(partial) {
        auto read = read_all();
        assert(begin_access(f.context,f.out,&read)==FORT_SCOPE_UNINITIALIZED);
    }
    // Dead intermediate and old output need no publication at retirement.
    const auto before=f.stats().download_bytes;
    check(fort_scope_retire_v1(f.context,f.b));
    assert(f.stats().download_bytes==before);
    check(fort_scope_close(f.context));
    std::puts("CUDA launches accepted");
}
