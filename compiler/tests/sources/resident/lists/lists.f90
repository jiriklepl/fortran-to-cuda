module lists
implicit none
type point
  integer :: zk = 0
  real(8) :: ustar = 0
  real(8) :: pad(5) = 0
end type
type container
  type(point), pointer :: points(:) => null()
end type
type(point), allocatable, target :: lower(:), upper(:), inner(:), none(:)
type(container) :: table(3, 2)
type(container) :: box
contains
subroutine step(u, by, total)
real(8), contiguous, intent(inout) :: u(:,:)
real(8), intent(in) :: by
real(8), intent(out) :: total
call relax(2d0)
call shift(by)
lower(2)%ustar = lower(2)%ustar + by
inner(1)%ustar = inner(1)%ustar + by
total = mean()
total = total + upper(3)%ustar
box%points(2)%ustar = box%points(2)%ustar + 4 * by
call gather(u)
end subroutine
subroutine relax(scale)
real(8), intent(in) :: scale
integer :: k
do k = 1, size(lower)
  lower(k)%ustar = scale * lower(k)%ustar
end do
do k = 1, size(upper)
  upper(k)%ustar = scale * upper(k)%ustar + 1
end do
end subroutine
subroutine shift(by)
real(8), intent(in) :: by
integer :: i, k
do i = 1, 3
  do k = 1, size(table(i,2)%points)
    table(i,2)%points(k)%ustar = table(i,2)%points(k)%ustar + by
  end do
end do
end subroutine
real(8) function mean() result(res)
integer :: i, j, k, n
res = 0
n = 0
if (any(lower%zk == 1)) then
!$omp parallel reduction(+:res,n)
do j = 1, 2
  do i = 1, 3
    !$omp do private(k) schedule(guided,5)
    do k = 1, size(table(i,j)%points)
      if (table(i,j)%points(k)%zk == 1) then
        res = res + table(i,j)%points(k)%ustar
        n = n + 1
      end if
    end do
    !$omp end do nowait
  end do
end do
!$omp end parallel
end if
res = res / max(n, 1)
end function
subroutine gather(u)
real(8), contiguous, intent(inout) :: u(:,:)
integer :: i, k
do i = 1, 3
  do k = 1, size(table(i,1)%points)
    u(k, i) = u(k, i) + table(i,1)%points(k)%ustar
  end do
end do
end subroutine
end module
