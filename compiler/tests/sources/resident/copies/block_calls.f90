module writers
contains
  subroutine write_y(x)
    real(8), intent(inout) :: x(:,:)
    x(1,1) = 3
  end subroutine
end module
module readers
  implicit none
  real(8), allocatable :: shared(:, :)
contains
  subroutine scale(x)
    real(8), contiguous, intent(in) :: x(-1:, -1:)
    integer :: i, j
    do j = lbound(x, 2), ubound(x, 2)
      do i = lbound(x, 1), ubound(x, 1)
        shared(i,j) = x(i,j)
      end do
    end do
  end subroutine
end module
module work
  use readers, only: shared
contains
  subroutine middle(y)
    real(8), intent(inout) :: y(-1:, -1:)
    block
      use readers, only: apply => scale
      call apply(y)
    end block
    block
      use writers, only: apply => write_y
      call apply(y)
    end block
  end subroutine

end module
