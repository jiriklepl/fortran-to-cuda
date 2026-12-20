module faces
implicit none
type :: face
  real(8), allocatable :: flux(:), next(:)
end type
type(face) :: f
contains
subroutine smooth()
integer :: i
do i = 2, size(f % flux) - 1
  f % next(i) = 0.5d0 * (f % flux(i-1) + f % flux(i+1))
end do
end subroutine
subroutine swap()
real(8), allocatable :: tmp(:)
call move_alloc(f % flux, tmp)
call move_alloc(f % next, f % flux)
call move_alloc(from=tmp, to=f % next)
end subroutine
subroutine step()
call smooth()
call swap()
end subroutine
end module
