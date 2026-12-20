subroutine reference_host(a,value,nx,ny,nz) bind(C)
  use iso_c_binding
  use native_host_module
  integer(c_int),intent(in)::nx,ny,nz
  real(c_double),intent(inout)::a(nx,ny,nz)
  real(c_double),intent(in)::value
  call native_host_coherence(a,value,nx,ny,nz)
end subroutine
subroutine reference_bounds(bounds,a,n) bind(C)
  use iso_c_binding
  use native_device_bounds_module
  integer(c_int),intent(in)::n
  integer(c_int),intent(inout)::bounds(4)
  real(c_double),intent(inout)::a(8)
  call native_device_bounds(bounds,a,n)
end subroutine
