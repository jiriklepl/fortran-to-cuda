program main
  use work
  implicit none
  type(frame) :: o
  allocate(o%s(n), source=1d0)
  !$fort enter
  call fill(o, n)
  block
    type(frame) :: k
    integer :: count
    k = o
    call fill(k, n)
    count = int(k%s(1))
    print '(i0)', count
  end block
  w = 1
  call set_values(w)
  block
    real(8) :: extent(size(w))
    print '(i0)', size(extent)
    block
      real(8) :: room(int(w(1)))
      print '(i0)', size(room)
    end block
  end block
  w = 1
  call set_values(w)
  block
    use work, only: local => w
    real(8) :: room(int(local(1)))
    print '(i0)', size(room)
  end block
  !$fort leave
  !$fort close
end program
