module timesteps
use kinds
implicit none
real(knd), allocatable :: uwm(:), vwm(:), wwm(:)
contains
subroutine IBMomentum(U, V, W)
  use ImmersedBoundary, only: Up => UIBPoints, &
                              Vp => VIBPoints, &
                              Wp => WIBPoints, &
                              Interpolate => TIBPoint_Interpolate
  real(knd), dimension(-2:,-2:,-2:), contiguous, intent(inout) :: U, V, W
  integer :: i
  if (size(Up) + size(Vp) + size(Wp)>0) then
    if (.not. allocated(Uwm)) allocate(Uwm(size(Up)))
    if (.not. allocated(Vwm)) allocate(Vwm(size(Vp)))
    if (.not. allocated(Wwm)) allocate(Wwm(size(Wp)))
    !$omp parallel
    !$omp do
    do i = 1, ubound(Up, 1)
        Uwm(i) = Interpolate(Up(i), U, -2)
    end do
    !$omp end do
    !$omp do
    do i = 1, ubound(Up, 1)
        U(Up(i)%xi, Up(i)%yj, Up(i)%zk) = Uwm(i)
    end do
    !$omp end do nowait
    !$omp do
    do i = 1, ubound(Vp, 1)
        Vwm(i) = Interpolate(Vp(i), V, -2)
    end do
    !$omp end do
    !$omp do
    do i = 1, ubound(Vp, 1)
        V(Vp(i)%xi, Vp(i)%yj, Vp(i)%zk) = Vwm(i)
    end do
    !$omp end do nowait
    !$omp do
    do i = 1, ubound(Wp, 1)
        Wwm(i) = Interpolate(Wp(i), W, -2)
    end do
    !$omp end do
    !$omp do
    do i = 1, ubound(Wp, 1)
        W(Wp(i)%xi, Wp(i)%yj, Wp(i)%zk) = Wwm(i)
    end do
    !$omp end do
    !$omp end parallel
  end if
end subroutine IBMomentum
end module
