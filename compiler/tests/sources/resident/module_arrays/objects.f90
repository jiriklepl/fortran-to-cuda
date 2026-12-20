module types
implicit none
type t
  real :: total(3)
end type
type(t) :: state
end module
module other
use types
implicit none
contains
subroutine bump(k)
  integer :: k
  state%total(k) = 0
end subroutine
end module
module first
use types
implicit none
contains
subroutine init()
  integer :: k
  do k = 1, 3
    state%total(k) = 1
  end do
end subroutine
end module
module second
use other, only: bump
implicit none
contains
subroutine step()
  integer :: k
  do k = 1, 3
    call bump(k)
  end do
end subroutine
end module
