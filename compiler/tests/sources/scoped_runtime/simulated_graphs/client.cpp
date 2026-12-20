
#include "scoped_graphs.hpp"
#include <cstring>
#include <iostream>
using fort_scoped::graphs::Cache;
struct Arguments {
    int *pointer; int scalar;
    void *values[2]; fort_scope_kernel_v1 descriptor;
    Arguments(void *function,int *out,int v):pointer(out),scalar(v),values{&pointer,&scalar},
        descriptor{1,0,function,{1,1,1},{32,1,1},0,values,2} {}
};
void check(cudaError_t status) { assert(status==cudaSuccess); }
int main(int argc,char **argv) {
    assert(argc==2); const std::string mode=argv[1];
    Cache cache; fort_scope_stats_v2 stats{}; stats.version=FORT_SCOPE_ABI_VERSION;
    int first=0,second=1; Arguments a(&add_identity,&first,2), b(&multiply_identity,&first,3);
    fort_scope_kernel_v1 group[2]={a.descriptor,b.descriptor}; bool attempted=false;
    // Reach a sequence as the runtime does: a first reach runs directly, which this stand-in does not do.
    const auto reach=[&](uint64_t key) {
        bool warmup=false; first=0;
        check(cache.observe(key,group,2,stats,warmup));
        if(!warmup) check(cache.submit(key,group,2,nullptr,stats,attempted));
        drain(); assert(first==(warmup?0:6));
    };
    if(mode=="parameter_cache" || mode=="parameter_cache_failure") {
        using fort_scoped::graphs::ArgumentValues;
        {
            unsigned char small=17,bytes[19]; double scalar=-0.0;
            for(size_t i=0;i<19;++i) bytes[i]=static_cast<unsigned char>(i+42);
            void *pointers[3]={&small,&scalar,bytes}; size_t sizes[3]={1,sizeof(scalar),sizeof(bytes)};
            auto descriptor=a.descriptor; descriptor.arguments=pointers; descriptor.argument_count=3;
            ArgumentValues packed; assert(packed.capture(descriptor,sizes));
            for(size_t i=0;i<3;++i) {
                assert(reinterpret_cast<uintptr_t>(packed.argument(i))%alignof(std::max_align_t)==0);
                assert(!std::memcmp(packed.argument(i),pointers[i],sizes[i]));
            }
            auto copy=packed; assert(copy==packed);
            bytes[0]=99; assert(packed.capture(descriptor,sizes)); assert(!(copy==packed));
            sizes[0]=std::numeric_limits<size_t>::max(); assert(!packed.capture(descriptor,sizes));
            sizes[0]=1; sizes[1]=0; assert(!packed.capture(descriptor,sizes));
            descriptor.argument_count=0; assert(packed.capture(descriptor,nullptr));
        }
        ArgumentValues owned[2]; const ArgumentValues *values[2]={&owned[0],&owned[1]};
        auto capture=[&]() {
            const size_t sizes[2]={sizeof(int *),sizeof(int)};
            for(int i=0;i<2;++i) {
                assert(owned[i].capture(group[i],sizes));
            }
        };
        capture(); check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==6);
        check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==24);
        assert(!stats.parameter_updates && !updates);
        a.scalar=4; b.scalar=5; capture();
        if(mode=="parameter_cache_failure") {
            failure="update";
            assert(cache.submit(7,group,2,nullptr,stats,attempted,values)!=cudaSuccess && !attempted);
            assert(pending.empty() && first==24 && stats.parameter_updates==1);
            failure.clear();
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==140);
            assert(stats.parameter_updates==2 && updates==3); // Retry only the uninstalled node.
        } else {
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==140);
            assert(stats.parameter_updates==2);
            b.pointer=&second; capture();
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==144 && second==5);
            assert(stats.parameter_updates==3);
            group[0].grid[0]=2; group[1].block[0]=64; group[1].shared_bytes=128;
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==148 && second==25);
            assert(stats.parameter_updates==5);
            a.scalar=7; // A raw call must invalidate the earlier cached bytes.
            check(cache.submit(7,group,2,nullptr,stats,attempted)); drain(); assert(first==155 && second==125);
            a.scalar=4; capture();
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==159 && second==625);
            assert(stats.parameter_updates==9);
            check(cache.submit(7,group,2,nullptr,stats,attempted,values)); drain(); assert(first==163 && second==3125);
            assert(stats.parameter_updates==9);
        }
    } else if(mode=="replay") {
        check(cache.submit(7,group,2,nullptr,stats,attempted)); assert(attempted);
        a.pointer=b.pointer=&second; a.scalar=4; b.scalar=5;
        group[0].grid[0]=8; group[1].block[0]=64; group[1].shared_bytes=128;
        check(cache.submit(7,group,2,nullptr,stats,attempted));
        a.scalar=b.scalar=999; // Values were borrowed only during submission.
        drain(); assert(first==6 && second==25);
        assert(stats.creations==1 && stats.instantiations==1 && stats.replays==1);
        assert(stats.parameter_updates==2 && stats.graph_submissions==2 && stats.logical_kernels==4);
    } else if(mode=="topology") {
        check(cache.submit(7,group,1,nullptr,stats,attempted));
        check(cache.submit(7,group,2,nullptr,stats,attempted));
        group[0]=b.descriptor;
        check(cache.submit(7,group,1,nullptr,stats,attempted));
        drain(); assert(first==36);
        assert(stats.creations==3 && stats.rebuilds==2 && stats.destructions==2);
    } else if(mode=="observe") {
        bool warmup=false;
        check(cache.observe(7,group,2,stats,warmup)); assert(warmup);
        check(cache.observe(8,group,2,stats,warmup)); assert(warmup);
        assert(events.empty() && !stats.creations && !stats.live_graphs);
        a.pointer=b.pointer=&second; a.scalar=4; b.scalar=5;
        check(cache.observe(7,group,2,stats,warmup)); assert(!warmup);
        check(cache.submit(7,group,2,nullptr,stats,attempted)); drain();
        assert(first==0 && second==25 && stats.live_graphs==1);
        group[0]=b.descriptor;
        check(cache.observe(7,group,1,stats,warmup)); assert(warmup);
        assert(!stats.live_graphs && stats.destructions==1);
        b.scalar=2;
        check(cache.observe(7,group,1,stats,warmup)); assert(!warmup);
        check(cache.submit(7,group,1,nullptr,stats,attempted)); drain();
        assert(second==50 && stats.live_graphs==1 && stats.creations==2 && stats.rebuilds==1);
    } else if(mode=="keys") {
        check(cache.submit(7,group,2,nullptr,stats,attempted));
        check(cache.submit(8,group,2,nullptr,stats,attempted));
        assert(stats.creations==2 && stats.live_graphs==2);
        drain(); assert(first==24);
    } else if(mode=="bounded") {
        // FORT_SCOPE_GRAPH_CACHE=32: 128 cold sequences, each reached twice, with a hot one reached between.
        const uint64_t hot=1000;
        reach(hot); reach(hot);
        for(uint64_t key=1;key<=128;++key) {
            reach(key);
            const auto replays=stats.replays;
            reach(hot); assert(stats.replays==replays+1);
            reach(key);
            assert(cache.size()<=32 && stats.live_graphs<=32 && live_execs<=32);
            assert(stats.destructions==stats.creations-stats.live_graphs);
        }
        assert(cache.size()==32 && stats.live_graphs==32 && stats.creations==129);
    } else if(mode=="default") {
        // With the default count: 1,025 sequences, each reached twice, leave the 1,024 reached last.
        for(uint64_t key=1;key<=1025;++key) { reach(key); reach(key); }
        assert(cache.size()==1024 && stats.live_graphs==1024 && stats.destructions==1);
    } else if(mode=="eviction_failure") {
        // FORT_SCOPE_GRAPH_CACHE=1: a failed eviction is reported, and the evicted sequence is gone.
        // Its graph counts as live until the cache is cleared, as that of a failed replacement does.
        reach(1); reach(1);
        failure="destroy_exec"; bool warmup=false;
        assert(cache.observe(2,group,2,stats,warmup)!=cudaSuccess && !warmup);
        failure.clear();
        assert(!cache.size() && stats.live_graphs==1 && !live_execs);
        reach(2); reach(2);
        assert(cache.size()==1 && stats.live_graphs==2);
    } else if(mode=="replacement_failure") {
        // A sequence that changes its kernels replaces its graph, whose destruction fails.
        reach(1); reach(1);
        failure="destroy_exec"; bool warmup=false;
        group[1]=a.descriptor;
        assert(cache.observe(1,group,2,stats,warmup)!=cudaSuccess && !warmup);
        failure.clear();
        assert(cache.size()==1 && stats.live_graphs==1 && !live_execs);
    } else {
        if(mode=="update" || mode=="launch") {
            check(cache.submit(7,group,2,nullptr,stats,attempted)); drain(); assert(first==6);
        }
        failure=mode;
        assert(cache.submit(7,group,2,nullptr,stats,attempted)!=cudaSuccess);
        assert(attempted==(mode=="launch"));
        assert(pending.empty());
        failure.clear();
        check(cache.submit(7,group,2,nullptr,stats,attempted)); drain();
        assert(first==((mode=="update" || mode=="launch")?24:6));
    }
    check(cache.clear(stats));
    assert(!stats.live_graphs && !live_graphs && !live_execs);
    assert(stats.creations==stats.destructions);
    assert(events.size()>=2 && events[events.size()-2]=="destroy_exec" && events.back()=="destroy_graph");
    std::cout << "simulated CUDA graph cache accepted: " << mode << '\n';
}
