module host
implicit none
real(8) :: tick(10), step(10), outside(10), cell(10)
real(8), target :: level(10), scale(10), relayed(10)
contains
subroutine s()
use counters
use generics
use hidden
use closed
use relay
type cell
real(8) :: v
end type
real(8) :: x
x = tick(1) + step(1) + outside(1) + level(1) + scale(1) + relayed(1)
x = x + shown + opened + passed(1)
end subroutine
end module
