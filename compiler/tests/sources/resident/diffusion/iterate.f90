program main
  use kinds, only: knd
  use iterations, only: momentum, scalar
  implicit none
  integer, parameter :: nx = 9, ny = 8, nz = 7, tn = 4
  real(knd), dimension(0:nx+1,0:ny+1,0:nz+1) :: nu, ap, old, u, work, c
  integer :: masked(0:nx+1,0:ny+1,0:nz+1)
  logical, dimension(0:nx+1,0:ny+1,0:nz+1) :: x_open, y_open
  real(knd) :: d(0:nx), s(3)
  integer :: i, j, k, step

  do k = 0, nz+1
    do j = 0, ny+1
      do i = 0, nx+1
        nu(i,j,k) = 1 + mod(3*i + 5*j + 7*k, 11) / 10._knd
        old(i,j,k) = mod(7*i + 3*j + 5*k, 13) / 3._knd
        ap(i,j,k) = 1 / (1 + 12*nu(i,j,k))
        masked(i,j,k) = merge(1, 0, mod(i + 2*j + 3*k, 17) == 0)
        x_open(i,j,k) = mod(i + j + k, 5) /= 0
        y_open(i,j,k) = mod(2*i + j + k, 7) /= 0
      end do
    end do
  end do
  d = [(1 + i / 8._knd, i = 0, nx)]
  u = old
  c = old
  work = 0

  !$fort enter
  do step = 1, 3
    call momentum(nx, ny, nz, tn, 0.25_knd, nu, ap, old, masked, x_open, y_open, u, work, s(1))
    call scalar(nx, ny, nz, tn, 4._knd, nu, ap, old, masked, .true., d, c, s(2))
    call scalar(nx, ny, nz, tn, 4._knd, nu, ap, old, masked, .false., d, c, s(3))
    print *, s
  end do
  !$fort leave
  print *, u, c
end program main
