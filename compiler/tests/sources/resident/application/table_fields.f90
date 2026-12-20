module walls
implicit none
type point
integer :: zk
real(8) :: ustar
end type
type list
type(point), pointer :: points(:) => null()
end type
type(point), allocatable, target :: lower(:)
type(list) :: faces(2)
contains
subroutine fluxes()
integer :: k
do k = 1, size(lower)
lower(k)%ustar = 2 * lower(k)%ustar * lower(k)%zk
enddo
end subroutine
real(8) function mean() result(res)
integer :: i, n
res = 0
n = 0
do i = 1, 2
n = n + count(faces(i)%points%zk == 1)
res = res + sum(faces(i)%points%ustar, mask = (faces(i)%points%zk == 1))
enddo
res = res / max(n, 1)
end function
end module
