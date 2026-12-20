#pragma once

#include "scoped_runtime.h"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>
void check(int status) {
    if(status) { std::fprintf(stderr,"status=%d: %s\n",status,fort_scope_error()); std::abort(); }
}
__global__ void produce(const double *a,double *b,int n,int first,int last,double add) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && i>=first && i<last) b[i]=a[i]+add;
}
__global__ void consume(const double *b,double *out,int n,int first,int last,double factor) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && i>=first && i<last) out[i]=factor*b[i];
}
struct Fixture {
    fort_scope_t context=0; fort_buffer_t a=0,b=0,out=0,other=0;
    double host_a[8],host_b[8]{},host_out[8]{},host_other[8]{};
    double *pa=nullptr,*pb=nullptr,*po=nullptr;
    size_t extent[1]={8},lo[1]={0},hi[1]={8}; int64_t lower[1]={-3};
    fort_scope_section section{lo,hi};
    fort_scope_plan_binding producer[2]{},consumer[2]{};
    int n=8,first=0,last=8; double add=2,factor=3;
    void *produce_args[6]={&pa,&pb,&n,&first,&last,&add};
    void *consume_args[6]={&pb,&po,&n,&first,&last,&factor};
    fort_scope_graph_task_v1 tasks[2]{};
    Fixture(bool partial=false, const char *budget=nullptr) {
        check(fort_scope_create(0,&context));
        if(budget) check(fort_scope_set_device_budget(context,std::strtoull(budget,nullptr,10)));
        for(int i=0;i<8;++i) host_a[i]=i;
        for(auto item:{std::pair<double *,fort_buffer_t *>{host_a,&a},{host_b,&b},{host_out,&out}}) {
            const uint64_t identity=item.second==&a?1:item.second==&b?2:3;
            fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,item.first,extent,lower,1};
            check(fort_scope_register(context,identity,1,&layout,identity==1,item.second));
        }
        const fort_buffer_t handles[3]={a,b,out}; void *pointers[3]{};
        check(fort_scope_device_reserve_many_v1(context,handles,3,pointers));
        pa=static_cast<double *>(pointers[0]); pb=static_cast<double *>(pointers[1]); po=static_cast<double *>(pointers[2]);
        if(partial) { first=2; last=6; lo[0]=2; hi[0]=6; }
        fort_scope_access reads{0,1,&section,0,nullptr,0,nullptr};
        fort_scope_access writes{0,0,nullptr,1,&section,1,&section};
        producer[0]={a,reads}; producer[1]={b,writes};
        consumer[0]={b,reads}; consumer[1]={out,writes};
        tasks[0]={{1,0,reinterpret_cast<const void *>(produce),{1,1,1},{32,1,1},0,produce_args,6},producer,2};
        tasks[1]={{1,0,reinterpret_cast<const void *>(consume),{1,1,1},{32,1,1},0,consume_args,6},consumer,2};
    }
    // Queue the tasks in order and submit them as one group.
    int submit(const fort_scope_graph_task_v1 *list,size_t count,uint64_t key=17) {
        size_t sizes[6]={sizeof(double *),sizeof(double *),sizeof(int),sizeof(int),sizeof(int),sizeof(double)};
        for(size_t i=0;i<count;++i)
            if(const int status=fort_scope_graph_enqueue_v1(context,key+i,&list[i],sizes)) return status;
        return fort_scope_graph_flush_v1(context);
    }
    void run() { check(submit(tasks,2)); }
    fort_scope_graph_stats_v1 graph() {
        fort_scope_graph_stats_v1 result{}; check(fort_scope_graph_stats_get_v1(context,&result)); return result;
    }
    fort_scope_stats stats() {
        fort_scope_stats result{}; check(fort_scope_stats_get(context,&result)); return result;
    }
    fort_scope_graph_queue_stats_v1 queue() {
        fort_scope_graph_queue_stats_v1 result{}; check(fort_scope_graph_queue_stats_get_v1(context,&result)); return result;
    }
    void observe(fort_buffer_t handle) { check(fort_scope_observe_v1(context,&handle,1)); }
    int observe_all() { const fort_buffer_t handles[3]={a,b,out}; return fort_scope_observe_v1(context,handles,3); }
    void rebind() {
        fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,host_other,extent,lower,1};
        check(fort_scope_register(context,4,1,&layout,0,&other));
        auto *previous=po;
        check(fort_scope_device_reserve_many_v1(context,&other,1,reinterpret_cast<void **>(&po)));
        assert(previous!=po); consumer[1].buffer=other;
    }
};
