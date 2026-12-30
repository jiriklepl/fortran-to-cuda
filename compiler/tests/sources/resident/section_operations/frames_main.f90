program main
  use frames
  implicit none
  integer, parameter :: n = 3
  type(frame), target :: d
  real(8), allocatable :: u(:,:,:)
  allocate(d%u(-1:4,n,n), d%surface(0:3,n,n,2), d%in%u(2:5,n,n), u(6,n,n))

  ! `scale` changes its own factor.
  d%factor => d%u(-1,2,2)

  call reset
  !$fort enter
  call fill_whole(d, n)
  !$fort leave
  call show('fill_whole')

  call reset
  !$fort enter
  call fill_part(d, n)
  !$fort leave
  call show('fill_part')

  call reset
  !$fort enter
  call fill_fixed(d, n)
  !$fort leave
  call show('fill_fixed')

  call reset
  !$fort enter
  call double(d, n)
  !$fort leave
  call show('double')

  call reset
  !$fort enter
  call copy_in(d, u, n)
  !$fort leave
  call show('copy_in')

  call reset
  !$fort enter
  call copy_out(d, u, n)
  !$fort leave
  call show('copy_out')

  call reset
  !$fort enter
  call fill_nested(d, n)
  !$fort leave
  call show('fill_nested')

  call reset
  !$fort enter
  call fill_associate(d, n)
  !$fort leave
  call show('fill_associate')

  call reset
  !$fort enter
  call fill_type(d, n)
  !$fort leave
  call show('fill_type')

  call reset
  !$fort enter
  call fill_surface(d, n)
  !$fort leave
  call show('fill_surface')

  call reset
  !$fort enter
  call fill_constant(d, n)
  !$fort leave
  call show('fill_constant')

  call reset
  !$fort enter
  call fill_plain(u, n)
  !$fort leave
  call show('fill_plain')

  call reset
  !$fort enter
  call fill_plain_part(u, n)
  !$fort leave
  call show('fill_plain_part')

  call reset
  !$fort enter
  call shift(d, n)
  !$fort leave
  call show('shift')

  call reset
  !$fort enter
  call scale(d, n)
  !$fort leave
  call show('scale')
  !$fort close
contains
  subroutine reset
    call count_from(1, d%u)
    call count_from(101, u)
    call count_from(201, d%in%u)
    call count_from(301, d%v)
    call count_from(501, d%surface(:,:,:,1))
    call count_from(601, d%surface(:,:,:,2))
  end subroutine reset

  ! Give the elements consecutive numbers in array order.
  subroutine count_from(first, values)
    integer, intent(in) :: first
    real(8), intent(out) :: values(:,:,:)
    integer :: k
    values = reshape([(real(first + k, 8), k = 0, size(values) - 1)], &
      shape(values))
  end subroutine count_from

  subroutine show(name)
    character(*), intent(in) :: name
    call show_columns(name // ' d%u', d%u)
    call show_columns(name // ' u', u)
    call show_columns(name // ' d%in%u', d%in%u)
    call show_columns(name // ' d%v', d%v)
    call show_columns(name // ' d%surface(1)', d%surface(:,:,:,1))
    call show_columns(name // ' d%surface(2)', d%surface(:,:,:,2))
  end subroutine show

  ! Print each column with its place.
  subroutine show_columns(name, values)
    character(*), intent(in) :: name
    real(8), intent(in) :: values(:,:,:)
    integer :: i, j
    do j = 1, size(values, 3)
      do i = 1, size(values, 2)
        print '(a, 2(1x, i0), *(1x, g0))', name, i, j, values(:,i,j)
      end do
    end do
  end subroutine show_columns
end program main
