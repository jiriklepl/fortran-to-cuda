module tally
use sums
implicit none
contains
subroutine count()
!$omp parallel
call add(b, a)
!$omp end parallel
end subroutine
end module
