
#pragma once
#include <vector>
#include <string>
#include <cassert>
#include <algorithm>
using cudaError_t=int;
constexpr int cudaSuccess=0, cudaErrorMemoryAllocation=2, cudaErrorInvalidValue=1;
constexpr int cudaErrorNotSupported=3, cudaErrorLaunchFailure=4;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
struct cudaKernelNodeParams {
    void *func=nullptr; dim3 gridDim,blockDim; unsigned sharedMemBytes=0;
    void **kernelParams=nullptr, **extra=nullptr;
};
struct Node { void *function=nullptr; int *output=nullptr; int value=0; dim3 grid,block; unsigned shared=0; };
struct Graph { std::vector<Node *> nodes; };
struct Execution { std::vector<Node> nodes; std::vector<Node *> originals; };
using cudaGraph_t=Graph *; using cudaGraphExec_t=Execution *;
using cudaGraphNode_t=Node *; using cudaStream_t=void *;
inline int add_identity=0,multiply_identity=0;
inline std::string failure;
inline int updates=0, live_graphs=0, live_execs=0;
inline std::vector<std::vector<Node>> pending;
inline std::vector<std::string> events;
inline Node value(const cudaKernelNodeParams *p) {
    return {p->func,*static_cast<int **>(p->kernelParams[0]),*static_cast<int *>(p->kernelParams[1]),
            p->gridDim,p->blockDim,p->sharedMemBytes};
}
inline void drain() {
    for(const auto &group:pending) for(const auto &node:group)
        if(node.function==&add_identity) *node.output+=node.value;
        else { assert(node.function==&multiply_identity); *node.output*=node.value; }
    pending.clear();
}
inline cudaError_t cudaGraphCreate(cudaGraph_t *out,unsigned) {
    events.push_back("create"); if(failure=="create") return 2;
    *out=new Graph; ++live_graphs; return 0;
}
inline cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t *out,cudaGraph_t graph,const cudaGraphNode_t *deps,
                                         size_t count,const cudaKernelNodeParams *params) {
    events.push_back("add");
    if(failure=="node" && !graph->nodes.empty()) return 2;
    assert(count==(graph->nodes.empty()?0u:1u));
    if(count) assert(deps && *deps==graph->nodes.back());
    *out=new Node(value(params)); graph->nodes.push_back(*out); return 0;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t *out,cudaGraph_t graph,void *,void *,size_t) {
    events.push_back("instantiate"); if(failure=="instantiate") return 2;
    *out=new Execution; ++live_execs;
    for(auto node:graph->nodes) { (*out)->nodes.push_back(*node); (*out)->originals.push_back(node); }
    return 0;
}
inline cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec,cudaGraphNode_t node,
                                                   const cudaKernelNodeParams *params) {
    events.push_back("update"); ++updates;
    if(failure=="update" && updates%2==0) return 2;
    auto found=std::find(exec->originals.begin(),exec->originals.end(),node);
    assert(found!=exec->originals.end()); exec->nodes[found-exec->originals.begin()]=value(params); return 0;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec,cudaStream_t) {
    events.push_back("launch"); if(failure=="launch") return 1;
    pending.push_back(exec->nodes); return 0;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
    events.push_back("destroy_exec"); delete exec; --live_execs; return failure=="destroy_exec"?2:0;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    events.push_back("destroy_graph"); for(auto node:graph->nodes) delete node; delete graph; --live_graphs; return 0;
}
