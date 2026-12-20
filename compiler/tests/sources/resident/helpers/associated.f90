module sources
implicit none
type volume
integer :: xi, zk
real(8) :: flux
end type
type(volume), allocatable :: volumes(:)
contains
subroutine add(temperature, k)
real(8), dimension(-2:,-2:), intent(inout) :: temperature
integer, intent(inout) :: k
integer :: i
associate (x => temperature, src => volumes)
do i = 1, size(src)
associate (xi => src(i)%xi, zk => src(i)%zk)
x(xi, zk) = x(xi, zk) + src(i) % flux
end associate
end do
end associate
associate (first => temperature(k, 1))
k = k + 1
first = 0
end associate
associate (part => temperature(1:2, 1))
part = 1
end associate
associate (n => k, cell => temperature(k, 2))
n = n + 1
cell = 0
end associate
end subroutine
end module
