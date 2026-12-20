
#pragma once
#include <cassert>
#include <cstdint>
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaErrorMemoryAllocation=1,cudaErrorUnknown=3,
    cudaStreamNonBlocking=1,cudaDevAttrMemoryPoolsSupported=1,
    cudaMemAllocationTypePinned=1,cudaMemLocationTypeDevice=1,cudaMemPoolAttrReleaseThreshold=1;
struct Stream {int device;};
struct Pool {int device;uint64_t threshold=0;};
using cudaStream_t=Stream*;
using cudaMemPool_t=Pool*;
struct cudaMemPoolProps {int allocType; struct {int type,id;} location;};
namespace fake {
inline int device=0,streams=0,pools=0,fail_at=0,stage=0;
inline bool supported=true;
inline bool fail(){return fail_at && ++stage==fail_at;}
}
inline int cudaStreamCreateWithFlags(cudaStream_t *out,int) {
    if(fake::fail())return cudaErrorMemoryAllocation;
    *out=new Stream{fake::device};++fake::streams;return 0;
}
inline int cudaStreamDestroy(cudaStream_t stream) {
    assert(stream && stream->device==fake::device);--fake::streams;delete stream;return 0;
}
inline int cudaDeviceGetAttribute(int *out,int,int device) {
    assert(device==fake::device);if(fake::fail())return cudaErrorUnknown;*out=fake::supported;return 0;
}
inline int cudaMemPoolCreate(cudaMemPool_t *out,const cudaMemPoolProps *props) {
    assert(props->location.id==fake::device);if(fake::fail())return cudaErrorMemoryAllocation;
    *out=new Pool{fake::device};++fake::pools;return 0;
}
inline int cudaMemPoolSetAttribute(cudaMemPool_t pool,int,const void *value) {
    assert(pool->device==fake::device);if(fake::fail())return cudaErrorUnknown;
    pool->threshold=*static_cast<const uint64_t*>(value);return 0;
}
inline int cudaMemPoolDestroy(cudaMemPool_t pool) {
    assert(pool && pool->device==fake::device);--fake::pools;delete pool;return 0;
}
