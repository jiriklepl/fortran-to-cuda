module walls
implicit none
type point
integer :: zk
real(8) :: ustar
end type
type list
type(point), pointer :: points(:) => null()
end type
type(point), allocatable, target :: lower(:), upper(:)
type(list) :: faces(2)
contains
subroutine fluxes()
integer :: k
do k = 1, size(lower)
lower(k)%ustar = 2 * lower(k)%ustar * lower(k)%zk
enddo
do k = 1, size(upper)
upper(k)%ustar = 3 * upper(k)%ustar
enddo
end subroutine
real(8) function mean() result(res)
integer :: i, k, n
res = 0
n = 0
if (.not. any(lower%zk == 1)) return
do i = 1, 2
do k = 1, size(faces(i)%points)
if (faces(i)%points(k)%zk == 1) then
res = res + faces(i)%points(k)%ustar
n = n + 1
endif
enddo
enddo
res = res / max(n, 1)
end function
end module
