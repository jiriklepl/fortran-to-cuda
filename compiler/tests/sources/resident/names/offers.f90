module counters
implicit none
integer :: calls = 0
contains
real(8) function tick(i)
integer, intent(in) :: i
calls = calls + 1
tick = i
end function
end module
module generics
implicit none
interface step
module procedure step_once
end interface
interface
! A function of no module.
real(8) function outside(x)
real(8), intent(in) :: x
end function
end interface
contains
real(8) function step_once(x)
real(8), intent(in) :: x
step_once = x
end function
end module
module hidden
implicit none
real(8), private :: level(10)
real(8) :: shown
end module
module closed
implicit none
private
real(8) :: scale(10)
real(8), public :: opened
end module
module source
implicit none
real(8) :: relayed(10), passed(10)
end module
module relay
use source
implicit none
private
public :: passed
end module
