module filters
  implicit none
  integer, parameter :: knd = kind(1.0d0)
contains
  subroutine filter5(u, dir)
    real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
    integer, intent(in) :: dir
    integer :: i, j, k, n(3)
    real(knd) :: tmp(-4:ubound(u,dir)+2)
    logical :: act(-4:ubound(u,dir)+2)
    n = ubound(u) - 3
    !$omp parallel do private(i, j, k, tmp, act)
    do k = 1, n(3)
      do j = 1, n(2)
        tmp(1:n(1)) = u(1:n(1),j,k)
        act(1:n(1)) = u(1:n(1),j,k) > 0
        call line(u(:,j,k), tmp, act)
      end do
    end do
    !$omp end parallel do
  contains
    subroutine line(l, tmp, act)
      real(knd), intent(inout) :: l(-2:)
      real(knd), intent(inout) :: tmp(-4:)
      logical, intent(inout) :: act(-4:)
      integer :: m, nd
      nd = n(dir)
      act(-4:0) = .false.
      act(nd+1:nd+5) = .false.
      do m = 1, nd
        if (.not. act(m)) cycle
        l(m) = tmp(m) + 0.5_knd * (tmp(m-1) - tmp(m))
      end do
    end subroutine line
  end subroutine filter5

  subroutine gradient(u, s)
    real(knd), intent(in) :: u(:,:,:)
    real(knd), intent(inout) :: s(:,:,:)
    real(knd) :: g(3)
    integer :: i, j, k
    !$omp parallel do private(i, j, k, g)
    do k = 2, size(u,3) - 1
      do j = 2, size(u,2) - 1
        do i = 2, size(u,1) - 1
          call differences(g, i, j, k)
          s(i,j,k) = g(1) + g(2) + g(3)
        end do
      end do
    end do
    !$omp end parallel do
  contains
    pure subroutine differences(g, i, j, k)
      real(knd), intent(out) :: g(3)
      integer, intent(in) :: i, j, k
      g(1) = u(i+1,j,k) - u(i-1,j,k)
      g(2) = u(i,j+1,k) - u(i,j-1,k)
      g(3) = u(i,j,k+1) - u(i,j,k-1)
    end subroutine differences
  end subroutine gradient
end module filters
