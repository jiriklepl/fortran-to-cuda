
#include "runtime.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdio>
#define CUCH(call) do { const cudaError_t status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(EXIT_FAILURE); } } while (0)
template<class T> __global__ void evaluate(const T* a,const T* b,T* reference,T* candidate,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        reference[i]=a[i]/b[i];
        candidate[i]=generated_kernels::numeric::divide(a[i],b[i]);
        reference[n+i]=(i-41)/b[i];
        candidate[n+i]=generated_kernels::numeric::divide(i-41,b[i]);
    }
}
template<class T,class U,int M,int E> void check() {
    constexpr U sign=U(1)<<(sizeof(U)*8-1), exponent=U((1<<E)-1)<<M;
    const U special[]={0,sign,1,sign|1,(U(1)<<M)-1,U(1)<<M,exponent-1,
        sign|(exponent-1),exponent,sign|exponent,exponent|1,exponent|(U(1)<<(M-1)),
        exponent|12345,sign|exponent|54321, U((1<<(E-1))-1)<<M,
        sign|(U((1<<(E-1))-1)<<M)};
    const int power_count=(1<<E)*32,n=power_count+8192;
    std::vector<T> a(n),b(n),reference(n*2),candidate(n*2);
    uint64_t state=0x123456789abcdef0ULL;
    auto random=[&](){state^=state<<13;state^=state>>7;state^=state<<17;return U(state);};
    for(int i=0;i<n;++i) {
        U av=i%32<16?special[i%16]:random();
        U bv=i<power_count?(U(i/32)<<M)|((i&1)?sign:0):i%32<16?special[i%16]:random();
        std::memcpy(&a[i],&av,sizeof(T));std::memcpy(&b[i],&bv,sizeof(T));
    }
    T *da,*db,*dr,*dc;
    CUCH(cudaMalloc(&da,n*sizeof(T)));CUCH(cudaMalloc(&db,n*sizeof(T)));
    CUCH(cudaMalloc(&dr,n*2*sizeof(T)));CUCH(cudaMalloc(&dc,n*2*sizeof(T)));
    CUCH(cudaMemcpy(da,a.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    CUCH(cudaMemcpy(db,b.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    evaluate<<<(n+255)/256,256>>>(da,db,dr,dc,n);CUCH(cudaGetLastError());CUCH(cudaDeviceSynchronize());
    CUCH(cudaMemcpy(reference.data(),dr,n*2*sizeof(T),cudaMemcpyDeviceToHost));
    CUCH(cudaMemcpy(candidate.data(),dc,n*2*sizeof(T),cudaMemcpyDeviceToHost));
    for(int i=0;i<2*n;++i)if(std::memcmp(&reference[i],&candidate[i],sizeof(T))) {
        std::fprintf(stderr,"division mismatch: width %zu, sample %d\n",sizeof(T),i);std::exit(2);
    }
    CUCH(cudaFree(da));CUCH(cudaFree(db));CUCH(cudaFree(dr));CUCH(cudaFree(dc));
    std::printf("PASS %zu %d\n",sizeof(T),2*n);
}
int main(){check<float,uint32_t,23,8>();check<double,uint64_t,52,11>();}
