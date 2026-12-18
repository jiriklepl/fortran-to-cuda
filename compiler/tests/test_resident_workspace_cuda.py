"""
Integrated lifetime milestone: queued private work survives source returns.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

CUDA = r"""
#include "scoped_runtime.h"
#include <cuda_runtime.h>
extern "C" int available() {
    int n=0; return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}
__global__ void fill(double *a, size_t n, double value) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) a[i]=value;
}
__global__ void consume(const double *a, double *b, size_t n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) b[i]+=a[i];
}
int worker(void *user,const fort_scope_external_view_v1 *v,size_t n,void *stream,int *started) {
    *started=0;
    if(n!=2 || v[0].bytes!=v[1].bytes) return FORT_SCOPE_ARGUMENT;
    *started=1;
    fill<<<17,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(v[0].device),v[0].bytes/8,*static_cast<double *>(user));
    if(cudaGetLastError()!=cudaSuccess) return FORT_SCOPE_EXECUTION;
    consume<<<17,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(v[0].device),static_cast<double *>(v[1].device),v[0].bytes/8);
    return cudaGetLastError()==cudaSuccess ? FORT_SCOPE_OK : FORT_SCOPE_EXECUTION;
}
extern "C" int enqueue(int64_t context,int64_t work,int64_t output,double value) {
    fort_scope_access overwrite{FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access update{FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_external_binding_v1 bindings[]={{work,FORT_SCOPE_REAL64,3,8,overwrite},{output,FORT_SCOPE_REAL64,3,8,update}};
    fort_scope_external_call_v1 call{1,0,bindings,2,0,0};
    fort_scope_external_report_v1 report{};
    return fort_scope_external_execute_v1(context,&call,worker,&value,&report);
}
__global__ void set(double *a, size_t n, double value) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) a[i]=value;
}
// Two kernels that the command queue holds back: one sets the work array to value, the other adds it to output.
extern "C" int enqueue_held(int64_t context,int64_t work,int64_t output,double value) {
    fort_buffer_t handles[2]={static_cast<fort_buffer_t>(work),static_cast<fort_buffer_t>(output)};
    void *devices[2]{};
    if(const int status=fort_scope_device_reserve_many_v1(context,handles,2,devices)) return status;
    fort_scope_layout layout{};
    if(const int status=fort_scope_layout_get(context,handles[0],&layout)) return status;
    size_t n=1;
    for(uint32_t i=0;i<layout.rank;++i) n*=layout.extents[i];
    fort_scope_access overwrite{FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access read{FORT_SCOPE_READ_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_access update{FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL,0,nullptr,0,nullptr,0,nullptr};
    fort_scope_plan_binding setting[1]={{handles[0],overwrite}};
    fort_scope_plan_binding adding[2]={{handles[0],read},{handles[1],update}};
    void *set_arguments[3]={&devices[0],&n,&value};
    void *add_arguments[3]={&devices[0],&devices[1],&n};
    const size_t set_sizes[3]={sizeof(void *),sizeof(size_t),sizeof(double)};
    const size_t add_sizes[3]={sizeof(void *),sizeof(void *),sizeof(size_t)};
    const fort_scope_graph_task_v1 set_task{{1,0,reinterpret_cast<const void *>(set),{4,1,1},{128,1,1},0,set_arguments,3},setting,1};
    const fort_scope_graph_task_v1 add_task{{1,0,reinterpret_cast<const void *>(consume),{4,1,1},{128,1,1},0,add_arguments,3},adding,2};
    if(const int status=fort_scope_graph_enqueue_v1(context,31,&set_task,set_sizes)) return status;
    return fort_scope_graph_enqueue_v1(context,32,&add_task,add_sizes);
}
extern "C" int64_t held(int64_t context) {
    fort_scope_graph_queue_stats_v1 stats{};
    if(fort_scope_graph_queue_stats_get_v1(context,&stats)) return -1;
    return static_cast<int64_t>(stats.pending_tasks);
}
"""

FORTRAN = dedent("""
    program test
      use iso_c_binding
      use fort_scoped_memory
      use fort_resident_domain
      implicit none
      interface
        integer(c_int) function available() bind(C)
          import c_int
        end function
        integer(c_int) function enqueue(context,work,output,value) bind(C)
          import c_int,c_int64_t,c_double
          integer(c_int64_t),value :: context,work,output
          real(c_double),value :: value
        end function
        integer(c_int) function enqueue_held(context,work,output,value) bind(C)
          import c_int,c_int64_t,c_double
          integer(c_int64_t),value :: context,work,output
          real(c_double),value :: value
        end function
        integer(c_int64_t) function held(context) bind(C)
          import c_int64_t
          integer(c_int64_t),value :: context
        end function
      end interface
      type(resident_domain) :: owner
      type(fort_scope_stats) :: stats
      real(c_double),pointer,contiguous :: work(:,:,:),other(:,:,:)
      real(c_double),target :: output(-2:254,4:16,-7:-5)=0
      type(c_ptr) :: address
      integer(c_int64_t) :: handle,original,result_handle,other_handle,waits,downloads
      integer :: i
      character(20) :: mode
      if (available()==0) stop 77
      call get_command_argument(1,mode)
      if (trim(mode)=='status') call resident_require(FORT_SCOPE_UNINITIALIZED)
      call owner%begin_epoch(0_c_int,8388608_c_size_t)
      result_handle=owner%bind_real64(output,lbound(output),.true.,origin='test::output')
      if (trim(mode)=='type') then
        handle=owner%register_storage(c_loc(output),shape(output,kind=c_size_t),int(lbound(output),c_int64_t), &
                                      FORT_SCOPE_INTEGER32,4_c_size_t,.true.,.false.,'test::mask')
        error stop 'type change accepted'
      endif
      if (trim(mode)=='persistent') then
        handle=owner%bind_real64(output,lbound(output),.true.,persistent=.true.)
        error stop 'persistence change accepted'
      endif
      if (trim(mode)=='rank') then
        handle=owner%register_storage(c_loc(output),[size(output,kind=c_size_t)],[1_c_int64_t], &
                                      FORT_SCOPE_REAL64,8_c_size_t,.true.,.false.)
        error stop 'rank change accepted'
      endif
      if (trim(mode)=='shape') then
        handle=owner%bind_real64(output(:,:,-7:-6),lbound(output),.true.)
        error stop 'shape change accepted'
      endif
      if (trim(mode)=='retire') then
        ! The site keeps one idle slot (FORT_RESIDENT_WORK_SHAPES=1).
        call owner%work(19_c_int64_t,lbound(output),ubound(output),work)
        handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
        call resident_require(enqueue_held(owner%context,handle,result_handle,3.0_c_double))
        if (held(owner%context)/=2) error stop 'kernels not held back'
        call owner%work_done(work)
        call resident_require(fort_scope_stats_get(owner%context,stats))
        waits=stats%waits; downloads=stats%downloads
        ! A shape of as many elements: when its slot comes back, the site retires the slot that the held kernels use.
        call owner%work(19_c_int64_t,[1,1,1],[13,257,3],other)
        if (held(owner%context)/=2) error stop 'slot retired before the site was over its limit'
        call owner%work_done(other)
        if (held(owner%context)/=0) error stop 'slot retired before its kernels were submitted'
        call resident_require(fort_scope_stats_get(owner%context,stats))
        if (stats%waits/=waits+1) error stop 'slot retired without waiting for its kernels'
        if (stats%downloads/=downloads) error stop 'dead values of a retired slot downloaded'
        if (owner%kept([handle])) error stop 'retired slot still kept'
        ! The slot that stays is lent again.
        call owner%work(19_c_int64_t,[1,1,1],[13,257,3],other)
        other_handle=owner%bind_real64(other,lbound(other),.false.,persistent=.true.)
        call resident_require(enqueue_held(owner%context,other_handle,result_handle,4.0_c_double))
        call owner%work_done(other)
        call owner%close()
        if (any(output/=7)) error stop 'kernels of a retired slot lost their values'
        print '(a)','PASS retired slot'
        stop
      endif
      do i=1,40
        call owner%work(17_c_int64_t,lbound(output),ubound(output),work)
        if (any(lbound(work)/=lbound(output)).or.any(ubound(work)/=ubound(output))) error stop 'bounds'
        handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
        if (i==1) then
          original=handle; address=c_loc(work)
        endif
        if (handle/=original.or..not.c_associated(address,c_loc(work))) error stop 'not reused'
        if (trim(mode)=='overlap') then
          ! A call that is still under way has the storage: a second one, of a recursive procedure, gets its own.
          call owner%work(17_c_int64_t,lbound(output),ubound(output),other)
          if (associated(other,work)) error stop 'storage lent twice'
          call owner%work_done(other)
          call owner%work_done(work)
          print '(a)','PASS second use of a site'
          stop
        endif
        call resident_require(enqueue(owner%context,handle,result_handle,real(i,c_double)))
        call owner%work_done(work)
        if (associated(work)) error stop 'borrow not revoked'
      enddo
      call resident_require(fort_scope_stats_get(owner%context,stats))
      if (stats%allocations/=2.or.stats%uploads/=1.or.stats%downloads/=0.or.stats%waits/=0) then
        print *,stats
        error stop 'unexpected allocation, payload movement or synchronization'
      endif
      ! Different layout and different site cannot alias the old allocation.
      call owner%work(17_c_int64_t,[1,1,1],[5,3,2],other)
      if (c_associated(address,c_loc(other))) error stop 'shape alias'
      call owner%work_done(other)
      call owner%work(18_c_int64_t,lbound(output),ubound(output),other)
      other_handle=owner%bind_real64(other,lbound(other),.false.,persistent=.true.)
      if (other_handle==original) error stop 'site alias'
      call owner%work_done(other)
      call owner%end_epoch()
      if (any(output/=820)) error stop 'queued consumer lost previous values'
      call resident_require(fort_scope_stats_get(owner%context,stats))
      if (stats%downloads/=1.or.stats%download_bytes/=size(output)*8) error stop 'private workspace downloaded'
      call owner%begin_epoch(0_c_int,8388608_c_size_t)
      call owner%work(17_c_int64_t,lbound(output),ubound(output),work)
      handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
      if (handle/=original) error stop 'workspace lost at epoch boundary'
      result_handle=owner%bind_real64(output,lbound(output),.true.)
      call resident_require(enqueue(owner%context,handle,result_handle,2.0_c_double))
      call owner%work_done(work)
      call owner%close()
      if (any(output/=822).or.owner%active.or.owner%domain/=0) error stop 'close ordering'
      print *, 'PASS domain-owned workspace'
    end program
    """)


@pytest.fixture(scope="module")
def workspace_program(tmp_path_factory) -> Path:
    """Build the program of the domain's lent storage; return it."""
    tmp_path = tmp_path_factory.mktemp("workspace")
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    fc = shutil.which("gfortran-15") or shutil.which("gfortran")
    if not all((nvcc, host, fc)):
        pytest.skip("CUDA/Fortran toolchain unavailable")
    cuda, source = tmp_path / "worker.cu", tmp_path / "main.f90"
    cuda.write_text(CUDA)
    source.write_text(FORTRAN)

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, timeout=180
        )
        assert result.returncode == 0, result.stdout + result.stderr

    objects = []
    for path in (cuda, RUNTIME / "scoped_runtime.cu"):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_86",
                "-ccbin",
                host,
                "-I",
                str(RUNTIME),
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    for path in (
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        source,
    ):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                fc,
                "-ffree-line-length-none",
                "-fcheck=all",
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    binary = tmp_path / "run"
    run([nvcc, "-ccbin", host, *objects, "-lgfortran", "-o", str(binary)])
    return binary


@pytest.mark.cuda
def test_domain_owned_workspace(workspace_program):
    binary = workspace_program
    env = {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    result = subprocess.run(
        [str(binary)], env=env, text=True, capture_output=True, timeout=30
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS domain-owned workspace" in result.stdout
    downloads = re.findall(
        r"FORT_SCOPED download .*?bytes=(\d+)", result.stderr
    )
    assert [int(n) for n in downloads] == [257 * 13 * 3 * 8] * 2
    nested = subprocess.run(
        [str(binary), "overlap"], text=True, capture_output=True, timeout=30
    )
    assert nested.returncode == 0, nested.stdout + nested.stderr
    assert "PASS second use of a site" in nested.stdout
    rejected = subprocess.run(
        [str(binary), "status"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert rejected.returncode != 0
    assert (
        "Resident runtime failed: UNINITIALIZED (status 7)" in rejected.stderr
    )
    registered = r"Registered:.*origin=test::output.*real64.*bytes=\s*8.*persistent=\s*F.*257\s+13\s+3"
    for mode, message, requested in (
        (
            "type",
            "contract",
            r"integer32.*bytes=\s*4.*persistent=\s*F.*257\s+13\s+3",
        ),
        (
            "persistent",
            "contract",
            r"real64.*bytes=\s*8.*persistent=\s*T.*257\s+13\s+3",
        ),
        ("rank", "rank", r"real64.*bytes=\s*8.*persistent=\s*F.*10023"),
        (
            "shape",
            "shape",
            r"real64.*bytes=\s*8.*persistent=\s*F.*257\s+13\s+2",
        ),
    ):
        rejected = subprocess.run(
            [str(binary), mode],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        assert rejected.returncode != 0
        assert f"storage {message} changed inside an epoch" in rejected.stderr
        assert re.search(
            r"Resident storage conflict: address=\d+ domain=\d+ epoch=\d+",
            rejected.stderr,
        )
        assert re.search(registered, rejected.stderr)
        assert re.search(r"Requested:.*" + requested, rejected.stderr)
        expected_origin = "test::mask" if mode == "type" else "unknown"
        assert "origin=" + expected_origin in rejected.stderr


@pytest.mark.cuda
def test_slot_retired_under_held_kernels_keeps_their_results(
    workspace_program,
):
    result = subprocess.run(
        [str(workspace_program), "retire"],
        env={**os.environ, "FORT_RESIDENT_WORK_SHAPES": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS retired slot" in result.stdout
