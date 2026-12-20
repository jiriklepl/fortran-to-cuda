
program run_law
  use law
  implicit none
  real(knd), allocatable :: u(:), w(:)
  integer :: i
  allocate(u(-2:120), w(-2:120), points(100), visc(100))
  do i = -2, 120
    u(i) = 1 + 0.3_knd * sin(0.2_knd * i)
    w(i) = 0.1_knd * cos(0.3_knd * i)
  end do
  do i = 1, 100
    points(i)%xi = i
    points(i)%zk = 1
    points(i)%z0 = 0
    points(i)%ustar = 0.05_knd
    points(i)%fixed = .false.
  end do
  u(90:) = 0
  w(90:) = 0
  visc = 0
  !$fort enter
  call fluxes(u, w, 1, 5)
  call fluxes(u, w, 3, 6)
  !$fort leave
  print '(3es25.17)', sum(points(:)%flux), sum(points(:)%ustar), sum(visc)
  print '(3es25.17)', points(1)%flux, points(100)%flux, visc(50)
  !$fort close
end program
