! The Nests of ELMM's implicit diffusion, from its revision ddb426f:
! - ImplicitDiffusion_Iterations in momentum_diffusion.f90, for U alone and with
!   averages of two values of nu in place of four
! - ScalarDiffusion_implicit in scalar_diffusion.f90
!
! test_component_maxima_stay_distinct covers three components in one region.
!
! Each sweeps one colour of the grid, so that a point's neighbours stay as they
! are meanwhile. OpenMP runs the sweeps in blocks of tn points a side.
module iterations
  use kinds, only: knd
  implicit none
contains

  subroutine momentum(nx, ny, nz, tn, a, nu, ap, old, masked, x_open, y_open, u, work, s)
    integer, intent(in) :: nx, ny, nz, tn
    real(knd), intent(in) :: a
    real(knd), dimension(0:nx+1,0:ny+1,0:nz+1), intent(in) :: nu, ap, old
    integer, dimension(0:nx+1,0:ny+1,0:nz+1), intent(in) :: masked
    logical, dimension(0:nx+1,0:ny+1,0:nz+1), intent(in) :: x_open, y_open
    real(knd), dimension(0:nx+1,0:ny+1,0:nz+1), intent(inout) :: u, work
    real(knd), intent(out) :: s
    integer :: i, j, k, bi, bj, bk
    real(knd) :: p, su

    su = 0
    !$omp parallel private(i,j,k,bi,bj,bk,p) reduction(max:su)
    !$omp do schedule(runtime) collapse(3)
    do bk = 1, nz, tn
      do bj = 1, ny, tn
        do bi = 1, nx, tn
          do k = bk, min(bk+tn-1, nz)
            do j = bj, min(bj+tn-1, ny)
              do i = bi + mod(bi+j+k-1, 2), min(bi+tn-1, nx), 2
                if (masked(i,j,k) <= 0) then
                  work(i,j,k) = 0
                  if (x_open(i+1,j,k)) work(i,j,k) = work(i,j,k) + nu(i+1,j,k) * u(i+1,j,k)
                  if (x_open(i,j,k)) work(i,j,k) = work(i,j,k) + nu(i,j,k) * u(i-1,j,k)
                  if (y_open(i,j+1,k)) work(i,j,k) = work(i,j,k) &
                    + 0.5_knd * (nu(i,j+1,k) + nu(i,j,k)) * u(i,j+1,k)
                  if (y_open(i,j,k)) work(i,j,k) = work(i,j,k) &
                    + 0.5_knd * (nu(i,j,k) + nu(i,j-1,k)) * u(i,j-1,k)
                  work(i,j,k) = work(i,j,k) + nu(i,j,k) * (u(i,j,k+1) + u(i,j,k-1))
                end if
              end do
            end do
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp do schedule(runtime) collapse(3)
    do bk = 1, nz, tn
      do bj = 1, ny, tn
        do bi = 1, nx, tn
          do k = bk, min(bk+tn-1, nz)
            do j = bj, min(bj+tn-1, ny)
              do i = bi + mod(bi+j+k-1, 2), min(bi+tn-1, nx), 2
                if (masked(i,j,k) <= 0) then
                  p = a * work(i,j,k) + old(i,j,k)
                  p = p * ap(i,j,k)
                  su = max(su, abs(p - u(i,j,k)))
                  u(i,j,k) = p
                end if
              end do
            end do
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp do schedule(runtime) collapse(3)
    do bk = 1, nz, tn
      do bj = 1, ny, tn
        do bi = 1, nx, tn
          do k = bk, min(bk+tn-1, nz)
            do j = bj, min(bj+tn-1, ny)
              do i = bi + mod(bi+j+k, 2), min(bi+tn-1, nx), 2
                if (masked(i,j,k) <= 0) then
                  work(i,j,k) = 0
                  if (x_open(i+1,j,k)) work(i,j,k) = work(i,j,k) + nu(i+1,j,k) * u(i+1,j,k)
                  if (x_open(i,j,k)) work(i,j,k) = work(i,j,k) + nu(i,j,k) * u(i-1,j,k)
                  if (y_open(i,j+1,k)) work(i,j,k) = work(i,j,k) &
                    + 0.5_knd * (nu(i,j+1,k) + nu(i,j,k)) * u(i,j+1,k)
                  if (y_open(i,j,k)) work(i,j,k) = work(i,j,k) &
                    + 0.5_knd * (nu(i,j,k) + nu(i,j-1,k)) * u(i,j-1,k)
                  work(i,j,k) = work(i,j,k) + nu(i,j,k) * (u(i,j,k+1) + u(i,j,k-1))
                end if
              end do
            end do
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp do schedule(runtime) collapse(3)
    do bk = 1, nz, tn
      do bj = 1, ny, tn
        do bi = 1, nx, tn
          do k = bk, min(bk+tn-1, nz)
            do j = bj, min(bj+tn-1, ny)
              do i = bi + mod(bi+j+k, 2), min(bi+tn-1, nx), 2
                if (masked(i,j,k) <= 0) then
                  p = a * work(i,j,k) + old(i,j,k)
                  p = p * ap(i,j,k)
                  su = max(su, abs(p - u(i,j,k)))
                  u(i,j,k) = p
                end if
              end do
            end do
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp end parallel
    s = su
  end subroutine momentum

  subroutine scalar(nx, ny, nz, tn, a, nu, ap, old, masked, uniform, d, c, s)
    integer, intent(in) :: nx, ny, nz, tn
    real(knd), intent(in) :: a
    real(knd), dimension(0:nx+1,0:ny+1,0:nz+1), intent(in) :: nu, ap, old
    integer, dimension(0:nx+1,0:ny+1,0:nz+1), intent(in) :: masked
    logical, intent(in) :: uniform
    real(knd), intent(in) :: d(0:max(nx,ny,nz))
    real(knd), intent(inout) :: c(0:nx+1,0:ny+1,0:nz+1)
    real(knd), intent(out) :: s
    integer :: i, j, k, bi, bj, bk
    real(knd) :: p

    s = 0
    if (uniform) then
      !$omp parallel private(i,j,k,bi,bj,bk,p) reduction(max:s)
      !$omp do schedule(runtime) collapse(3)
      do bk = 1, nz, tn
        do bj = 1, ny, tn
          do bi = 1, nx, tn
            do k = bk, min(bk+tn-1, nz)
              do j = bj, min(bj+tn-1, ny)
                do i = bi + mod(bi+j+k-1, 2), min(bi+tn-1, nx), 2
                  if (masked(i,j,k) <= 0) then
                    p = old(i,j,k) / a &
                      + ((nu(i+1,j,k) + nu(i,j,k)) * c(i+1,j,k) &
                         - (nu(i,j,k) + nu(i-1,j,k)) * (-c(i-1,j,k))) &
                      + ((nu(i,j+1,k) + nu(i,j,k)) * c(i,j+1,k) &
                         - (nu(i,j,k) + nu(i,j-1,k)) * (-c(i,j-1,k))) &
                      + ((nu(i,j,k+1) + nu(i,j,k)) * c(i,j,k+1) &
                         - (nu(i,j,k) + nu(i,j,k-1)) * (-c(i,j,k-1)))
                    p = p * ap(i,j,k)
                    s = max(s, abs(p - c(i,j,k)))
                    c(i,j,k) = p
                  end if
                end do
              end do
            end do
          end do
        end do
      end do
      !$omp end do
      !$omp do schedule(runtime) collapse(3)
      do bk = 1, nz, tn
        do bj = 1, ny, tn
          do bi = 1, nx, tn
            do k = bk, min(bk+tn-1, nz)
              do j = bj, min(bj+tn-1, ny)
                do i = bi + mod(bi+j+k, 2), min(bi+tn-1, nx), 2
                  if (masked(i,j,k) <= 0) then
                    p = old(i,j,k) / a &
                      + ((nu(i+1,j,k) + nu(i,j,k)) * c(i+1,j,k) &
                         - (nu(i,j,k) + nu(i-1,j,k)) * (-c(i-1,j,k))) &
                      + ((nu(i,j+1,k) + nu(i,j,k)) * c(i,j+1,k) &
                         - (nu(i,j,k) + nu(i,j-1,k)) * (-c(i,j-1,k))) &
                      + ((nu(i,j,k+1) + nu(i,j,k)) * c(i,j,k+1) &
                         - (nu(i,j,k) + nu(i,j,k-1)) * (-c(i,j,k-1)))
                    p = p * ap(i,j,k)
                    s = max(s, abs(p - c(i,j,k)))
                    c(i,j,k) = p
                  end if
                end do
              end do
            end do
          end do
        end do
      end do
      !$omp end do
      !$omp end parallel
    else
      !$omp parallel private(i,j,k,bi,bj,bk,p) reduction(max:s)
      !$omp do schedule(runtime) collapse(3)
      do bk = 1, nz, tn
        do bj = 1, ny, tn
          do bi = 1, nx, tn
            do k = bk, min(bk+tn-1, nz)
              do j = bj, min(bj+tn-1, ny)
                do i = bi + mod(bi+j+k-1, 2), min(bi+tn-1, nx), 2
                  p = old(i,j,k) / a &
                    + ((nu(i+1,j,k) + nu(i,j,k)) * c(i+1,j,k) / d(i) &
                       - (nu(i,j,k) + nu(i-1,j,k)) * (-c(i-1,j,k)) / d(i-1)) / d(i) &
                    + ((nu(i,j+1,k) + nu(i,j,k)) * c(i,j+1,k) / d(j) &
                       - (nu(i,j,k) + nu(i,j-1,k)) * (-c(i,j-1,k)) / d(j-1)) / d(j) &
                    + ((nu(i,j,k+1) + nu(i,j,k)) * c(i,j,k+1) / d(k) &
                       - (nu(i,j,k) + nu(i,j,k-1)) * (-c(i,j,k-1)) / d(k-1)) / d(k)
                  p = p * ap(i,j,k)
                  s = max(s, abs(p - c(i,j,k)))
                  c(i,j,k) = p
                end do
              end do
            end do
          end do
        end do
      end do
      !$omp end do
      !$omp do schedule(runtime) collapse(3)
      do bk = 1, nz, tn
        do bj = 1, ny, tn
          do bi = 1, nx, tn
            do k = bk, min(bk+tn-1, nz)
              do j = bj, min(bj+tn-1, ny)
                do i = bi + mod(bi+j+k, 2), min(bi+tn-1, nx), 2
                  p = old(i,j,k) / a &
                    + ((nu(i+1,j,k) + nu(i,j,k)) * c(i+1,j,k) / d(i) &
                       - (nu(i,j,k) + nu(i-1,j,k)) * (-c(i-1,j,k)) / d(i-1)) / d(i) &
                    + ((nu(i,j+1,k) + nu(i,j,k)) * c(i,j+1,k) / d(j) &
                       - (nu(i,j,k) + nu(i,j-1,k)) * (-c(i,j-1,k)) / d(j-1)) / d(j) &
                    + ((nu(i,j,k+1) + nu(i,j,k)) * c(i,j,k+1) / d(k) &
                       - (nu(i,j,k) + nu(i,j,k-1)) * (-c(i,j,k-1)) / d(k-1)) / d(k)
                  p = p * ap(i,j,k)
                  s = max(s, abs(p - c(i,j,k)))
                  c(i,j,k) = p
                end do
              end do
            end do
          end do
        end do
      end do
      !$omp end do
      !$omp end parallel
    end if
  end subroutine scalar

end module iterations
