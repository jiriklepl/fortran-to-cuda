! Routines that share columns `first` to `last` between two threads at each step.
! The columns go to `work`, which the first caller hands over.
module splits
use columns
implicit none
contains
recursive subroutine split(work, q, n, first, last)
procedure(column) :: work
integer, intent(in) :: n, first, last
real(8), contiguous, intent(inout) :: q(:,:)
integer :: middle
middle = (first + last)/2
if (first == last) then
  call work(q(:,first), n)
else
  !$omp parallel sections num_threads(2)
  !$omp section
  call split(work, q, n, first, middle)
  !$omp section
  call split(work, q, n, middle + 1, last)
  !$omp end parallel sections
end if
end subroutine
! The recursion stands in an internal routine that the threads call.
recursive subroutine split_inside(work, q, n, first, last)
procedure(column) :: work
integer, intent(in) :: n, first, last
real(8), contiguous, intent(inout) :: q(:,:)
integer :: middle
middle = (first + last)/2
if (first == last) then
  call work(q(:,first), n)
else
  !$omp parallel sections num_threads(2)
  !$omp section
  call half(first, middle)
  !$omp section
  call half(middle + 1, last)
  !$omp end parallel sections
end if
contains
subroutine half(from, to)
integer, intent(in) :: from, to
call split_inside(work, q, n, from, to)
end subroutine
end subroutine
! The threads stand elsewhere and are handed the internal routine.
recursive subroutine split_handed(work, q, n, first, last)
procedure(column) :: work
integer, intent(in) :: n, first, last
real(8), contiguous, intent(inout) :: q(:,:)
integer :: middle
middle = (first + last)/2
if (first == last) then
  call work(q(:,first), n)
else
  call run_both(half)
end if
contains
subroutine half(part)
integer, intent(in) :: part
if (part == 1) call split_handed(work, q, n, first, middle)
if (part == 2) call split_handed(work, q, n, middle + 1, last)
end subroutine
end subroutine
subroutine run_both(half)
interface
subroutine half(part)
integer, intent(in) :: part
end subroutine
end interface
!$omp parallel sections num_threads(2)
!$omp section
call half(1)
!$omp section
call half(2)
!$omp end parallel sections
end subroutine
end module
