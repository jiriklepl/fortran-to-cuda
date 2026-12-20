module gases
implicit none
type gas
  real(8) :: eps
end type
type(gas), allocatable :: species(:)
logical :: enabled = .false.
end module
module forces
implicit none
real(8), allocatable :: w(:), scalar(:)
contains
subroutine buoyancy()
  use gases, only: enabled
  if (enabled) then
    call apply(1)
    call apply(2)
  end if
contains
  subroutine apply(start)
    integer, intent(in) :: start
    integer :: i
    do i = start, size(w), 2
      w(i) = w(i) + theta(i)
    end do
  end subroutine

  real(8) function theta(i)
    use gases
    integer, intent(in) :: i
    integer :: n
    theta = 0
    do n = 1, size(species)
      theta = theta + species(n)%eps * scalar(i)
    end do
  end function
end subroutine
end module
