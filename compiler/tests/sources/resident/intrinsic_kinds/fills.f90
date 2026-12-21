module fills
use iso_fortran_env, only: real32
implicit none
real(8), allocatable :: field(:,:)
real(real32), allocatable :: plane(:,:)
contains
subroutine fill()
integer :: i, j
do j = 1, size(field, 2)
  do i = 1, size(field, 1)
    if (field(i, j) > 0) then
      plane(i, j) = real(field(i, j), real32)
    else
      plane(i, j) = -huge(1._real32)
    end if
  end do
end do
end subroutine
end module
