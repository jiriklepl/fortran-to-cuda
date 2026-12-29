module rows
  implicit none
contains
  subroutine fill(x,n)
    integer, intent(in) :: n
    integer, contiguous :: x(0:,:,:)
    integer i, j, k

    do k = 1, n
      do j = 1, n
        do i = 1+mod(j-k,2), n, 2
          x(i,j,k) = 100*i + 10*j + k
        end do
      end do
    end do
    do j = 1, n
      do i = j, n
        x(i,j,1) = x(i,j,1) + 2
      end do
    end do
    do j = 1, n
      do i = j+1, n
        x(i,j,1) = x(i,j,1) + 4
      end do
    end do
    do j = 1, n
      do i = n, j, -1
        x(i,j,1) = x(i,j,1) + 8
      end do
    end do
  end subroutine
end module
