
#include "scoped_runtime.h"
#include <cassert>
#include <stdexcept>
int worker(void *,const fort_scope_external_view_v1 *,size_t,void *,int *) {
    throw std::runtime_error("provider exception");
}
int main() {
    fort_scope_t context=0; fort_buffer_t buffer=0;
    assert(!fort_scope_create(0,&context));
    double host[2]={3,5}; size_t extents[1]={2}; int64_t lower[1]={-1};
    fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,host,extents,lower,1};
    assert(!fort_scope_register(context,1,1,&layout,1,&buffer));
    fort_scope_access access{}; access.flags=FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL;
    fort_scope_external_binding_v1 binding{buffer,FORT_SCOPE_REAL64,1,8,access};
    fort_scope_external_call_v1 call{1,0,&binding,1,0,0}; fort_scope_external_report_v1 report{};
    assert(fort_scope_external_execute_v1(context,&call,worker,nullptr,&report)==FORT_SCOPE_EXECUTION);
    assert(report.started==1 && !report.committed);
    assert(fort_scope_close(context)==FORT_SCOPE_EXECUTION);
    assert(host[0]==3 && host[1]==5);
}
