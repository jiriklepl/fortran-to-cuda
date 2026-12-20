module gases
implicit none
type gas
  integer :: id
  real(8) :: eps
  real(8) :: rate
  real(8) :: v(2)
end type
type(gas), allocatable :: species(:)
contains
subroutine raise()
  integer :: n
  do n = 1, size(species)
    species(n)%eps = species(n)%eps + 1
    species(n)%rate = species(n)%rate + 2
    species(n)%v(2) = species(n)%v(2) + 4
  end do
end subroutine
subroutine sum_rates(total)
  real(8), intent(out) :: total
  integer :: n
  total = 0
  do n = 1, size(species)
    total = total + rate_of(n)
    if (total < 0) print *, 'negative'
  end do
end subroutine
real(8) function rate_of(n)
  integer, intent(in) :: n
  rate_of = species(n)%rate
end function
end module
module forces
implicit none
real(8), allocatable :: w(:), scalar(:)
contains
subroutine buoyancy()
  call apply(1)
  call damp()
contains
  subroutine apply(start)
    integer, intent(in) :: start
    integer :: i
    do i = start, size(w)
      w(i) = w(i) + theta(i)
      if (w(i) < 0) print *, 'negative'
    end do
  end subroutine

  real(8) function theta(i)
    use gases
    integer, intent(in) :: i
    integer :: n
    theta = 0
    do n = 1, size(species)
      theta = theta + (species(n)%eps + species(n)%v(2)) * scalar(i)
    end do
  end function

  subroutine damp()
    integer :: n
    do n = 1, 3
      call halve(n)
      if (n < 0) print *, 'negative'
    end do
  end subroutine

  subroutine halve(n)
    use gases
    integer, intent(in) :: n
    species(n)%eps = species(n)%eps / 2
  end subroutine
end subroutine
end module
