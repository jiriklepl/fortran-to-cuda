#include "scoped_entry.hpp"
extern "C" int entry_read(fort_scope_t context, const fort_buffer_t *handles, size_t count) {
    fort_scoped::AccessBatch<128> task(context);
    fort_scope_access reads{}; reads.flags=FORT_SCOPE_READ_ALL;
    for(size_t i=0;i<count;++i) { const int status=task.add(handles[i],reads); if(status) return status; }
    const int status=task.begin(false); if(status) return status;
    task.executing();
    return task.finish();
}
extern "C" int entry_rebegin(fort_scope_t context, fort_buffer_t handle) {
    fort_scoped::AccessBatch<1> task(context);
    fort_scope_access reads{}; reads.flags=FORT_SCOPE_READ_ALL;
    int status=task.add(handle,reads); if(status) return status;
    status=task.begin(false); if(status) return status;
    if(task.begin(false)!=FORT_SCOPE_STATE) return -1;
    if(task.add(handle,reads)!=FORT_SCOPE_STATE) return -2;
    task.executing();
    return task.finish();
}
extern "C" int entry_cancel(fort_scope_t context, fort_buffer_t handle) {
    fort_scoped::AccessBatch<1> task(context);
    fort_scope_access write{}; write.flags=FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL;
    int status=task.add(handle,write); if(status) return status;
    status=task.begin(false); if(status) return status;
    task.cancel();
    // Reuse after cancellation must not retain the previous prepared flag.
    status=task.begin(false); if(status) return status;
    return FORT_SCOPE_OK; // Destructor cancels this second acquisition.
}
extern "C" int entry_export(fort_scope_t context, fort_buffer_t handle, fort_scope_plan_binding *out,
                             size_t capacity,size_t *count) {
    fort_scoped::AccessBatch<2> task(context);
    fort_scope_access reads{}; reads.flags=FORT_SCOPE_READ_ALL;
    int status=task.add(handle,reads); if(status) return status;
    status=task.add(handle,reads); if(status) return status;
    return task.export_bindings(out,capacity,count);
}
