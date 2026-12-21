module gases
implicit none
type gas
  integer :: id
  real(8) :: eps
end type
type(gas), allocatable :: species(:)
end module

module mix
implicit none
contains
function theta(s) result(r)
  use gases
  real(8), intent(in) :: s
  real(8) :: r
  integer :: n
  r = 0
  do n = 1, size(species)
    r = r + species(n)%eps * s
  end do
end function
end module

module forces
implicit none
real(8), allocatable :: w(:), scalar(:)
contains
subroutine bump()
  use gases
  integer :: n
  do n = 1, size(species)
    species(n)%eps = species(n)%eps + 1
  end do
end subroutine
subroutine buoyancy()
  use mix, only: theta
  integer :: i
  do i = 1, size(w)
    w(i) = w(i) + theta(scalar(i))
    if (w(i) < 0) print *, 'negative'
  end do
end subroutine
end module
