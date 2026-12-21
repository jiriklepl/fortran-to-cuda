
program test
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  interface
    integer(c_int) function available() bind(C)
      import c_int
    end function
  end interface
  type point
    integer(c_int) :: cell
    real(c_double) :: flux
  end type
  integer, parameter :: n=6000
  type(point), allocatable, target :: points(:)
  real(c_double), allocatable, target :: gone(:)
  type(resident_domain) :: owner
  integer(c_int64_t) :: handle, cells, flux
  integer(c_size_t) :: stride
  integer :: i, round
  if (available()==0) stop 77
  allocate(points(n))
  do i=1,n
    points(i)%cell=3*i
    points(i)%flux=0.5d0*i
  enddo
  stride=int(storage_size(points)/8,c_size_t)
  call owner%begin_epoch(0_c_int,268435456_c_size_t)
  do round=1,2
    ! As many bytes as the first field copy, and small enough to come from the heap.
    allocate(gone(n/2))
    gone=1
    handle=owner%bind(gone,[1],.true.,origin='test::gone')
    deallocate(gone)
    cells=owner%bind_field(c_loc(points(1)%cell),stride,size(points,kind=c_size_t),FORT_SCOPE_INTEGER32, &
                           .false.,origin='test::points%cell')
    flux=owner%bind_field(c_loc(points(1)%flux),stride,size(points,kind=c_size_t),FORT_SCOPE_REAL64, &
                          .true.,origin='test::points%flux')
    if (cells==0 .or. flux==0 .or. cells==flux .or. cells==handle .or. flux==handle) error stop 'field handles'
    ! The same field is the same copy.
    if (owner%bind_field(c_loc(points(1)%cell),stride,size(points,kind=c_size_t),FORT_SCOPE_INTEGER32, &
                         .false.)/=cells) error stop 'second copy of one field'
    call owner%observe([cells,flux])
    ! Publication ends the stale registration and gives the set-aside memory back.
    call owner%publish()
    do i=1,n
      if (points(i)%cell/=3*i .or. points(i)%flux/=0.5d0*i) error stop 'field values changed'
    enddo
  enddo
  call owner%close()
  print '(a)', 'PASS field copies avoid stale registrations'
end program
