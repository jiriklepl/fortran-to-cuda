program main
use work
real(8) :: u(0:64) = 1
!$fort enter
call scale(u, 64)
!$fort close
end program
