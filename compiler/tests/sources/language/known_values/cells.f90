module cells
implicit none
real(8), allocatable :: a(:,:,:)
integer, allocatable :: mask(:,:,:)
contains
subroutine smooth()
integer :: i, j, k, n
real(8) :: t
do k = 2, size(a, 3) - 1
  do j = 2, size(a, 2) - 1
    do i = 1, size(a, 1) - 2
      if (mask(i,j,k) > 0) then
        t = 0
        n = 0
        if (mask(i-1,j,k) <= 0) then
          t = t + a(i-1,j,k)
          n = n + 1
        end if
        if (mask(i+1,j,k) <= 0) then
          t = t + a(i+1,j,k)
          n = n + 1
        end if
        if (mask(i,j-1,k) <= 0) then
          t = t + a(i,j-1,k)
          n = n + 1
        end if
        if (mask(i,j+1,k) <= 0) then
          t = t + a(i,j+1,k)
          n = n + 1
        end if
        if (mask(i,j,k-1) <= 0) then
          t = t + a(i,j,k-1)
          n = n + 1
        end if
        if (mask(i,j,k+1) <= 0) then
          t = t + a(i,j,k+1)
          n = n + 1
        end if
        if (n > 0) then
          a(i,j,k) = t / n
        else
          t = a(i-1,j,k) + a(i+1,j,k)
        end if
      end if
    end do
  end do
end do
end subroutine
end module
