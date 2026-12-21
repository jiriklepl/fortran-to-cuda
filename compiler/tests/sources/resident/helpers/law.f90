
program law
  use walls
  implicit none
  real(knd), allocatable :: u(:)
  integer :: i, step
  allocate(u(200), points(64), visc(64))
  do i = 1, 200
    u(i) = 1 + 0.5_knd * sin(0.1_knd * i)
  end do
  do i = 1, 64
    points(i)%xi = 3 * i
    points(i)%distx = 0.01_knd * mod(i, 5)
    points(i)%disty = 0.002_knd * i
    points(i)%distz = 0.05_knd + 0.001_knd * i
    points(i)%ustar = 0.05_knd
  end do
  ! The last points see no flow: their friction velocity stays where it is.
  u(180:) = 0
  !$fort enter
  ! Each step starts from the friction velocities of the one before.
  do step = 1, 3
    call viscs(u)
  end do
  !$fort leave
  print '(2es25.17)', sum(visc), sum(points(:)%ustar)
  print '(4es25.17)', visc(1), visc(64), points(1)%ustar, points(64)%ustar
  !$fort close
end program
