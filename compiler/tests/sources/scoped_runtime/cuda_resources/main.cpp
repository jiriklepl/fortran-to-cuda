
#include "scoped_cuda_resources.hpp"
#include <cstring>
int main(int argc,char **argv) {
    using namespace fort_scoped::cuda_resources;
    assert(argc==2);
    Resources a;
    const char *mode=argv[1];
    if(!std::strcmp(mode,"failures")) {
        // A failure at any step leaves resources that destroy takes back whole.
        for(int i=1;i<=4;++i) {
            fake::stage=0;fake::fail_at=i;
            assert(create(0,a)!=cudaSuccess);
            assert(destroy(a)==0 && !a.stream && !a.pool && !fake::streams && !fake::pools);
        }
        return 0;
    }
    if(!std::strcmp(mode,"no-pools"))fake::supported=false;
    fake::device=1;
    assert(create(1,a)==0 && a.stream);
    assert(bool(a.pool)==fake::supported);
    if(a.pool)assert(a.pool->threshold==retained_limit);
    assert(destroy(a)==0 && !a.stream && !a.pool && !fake::streams && !fake::pools);
}
