program main
  use m
  implicit none
  integer n
  integer, allocatable :: t(:,:,:)
  real(8), allocatable :: x(:,:,:), u(:,:,:)
  real(8) s
  do n = 5,6
    allocate(x(0:n+1,0:n+1,0:n+1), u(0:n+1,0:n+1,0:n+1), t(n,n,n))
    x = 1
    x(1,1,1) = 101
    t = 0
    t(2,2,2) = 1
    x(2,2,2) = 9
    u = 2
    s = 3
    !$fort enter
    call sweep(n,4,x,u,t,s)
    !$fort leave
    print *, s, x(2,2,2)
    print *, x
    deallocate(x,u,t)
  end do
end program
