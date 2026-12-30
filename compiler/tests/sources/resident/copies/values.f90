! Each case of `step` hands an Entry another form of actual argument.
module values
  implicit none
  integer, parameter :: n = 24
  type point
    real(8) :: x = 0, y = 0
  end type
  type grid
    type(point) :: points(n)
  end type
  type, extends(point) :: series
    real(8), allocatable :: w(:, :)
  end type
  type(point) :: points(n)
  class(point), allocatable :: any_point
  type(grid) :: nested
  real(8), allocatable, target :: a(:, :)
contains
  subroutine divide(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    integer :: i
    do i = 1, min(size(p), size(w))
      p(i) = p(i) / w(i)
    end do
  end subroutine
  subroutine divide_first(p, w, m)
    integer, intent(in) :: m
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(m)
    integer :: i
    do i = 1, m
      p(i) = p(i) / w(i)
    end do
  end subroutine
  subroutine divide_plain(p, w)
    real(8) :: p(:), w(:)
    integer :: i
    do i = 1, min(size(p), size(w))
      p(i) = p(i) / w(i)
    end do
  end subroutine
  subroutine divide_where(p, chosen)
    real(8), intent(inout) :: p(:)
    logical, intent(in) :: chosen(:)
    integer :: i
    do i = 1, min(size(p), size(chosen))
      if (chosen(i)) p(i) = p(i) / 4
    end do
  end subroutine
  subroutine double(w)
    real(8), intent(inout) :: w(:)
    integer :: i
    do i = 1, size(w)
      w(i) = 2 * w(i)
    end do
  end subroutine
  function add(v, w) result(r)
    real(8), intent(in) :: v(:), w(:)
    real(8) :: r(size(v))
    r = v + w
  end function
  function find_column(k) result(r)
    integer, intent(in) :: k
    real(8), pointer :: r(:)
    r => a(:, k)
  end function
  subroutine step(form, p, w, first)
    character(*), intent(in) :: form
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:), first
    integer :: i
    select case (form)
    case ('constructor')
      call divide(p, [first, w(1:n - 1)])
    case ('implied do')
      call divide(p, [(w(i) * i, i = 1, n)])
    case ('operation')
      call divide(p, w * first)
    case ('parentheses')
      call divide(p, (w))
    case ('intrinsic')
      call divide(p, abs(w))
    case ('keywords')
      call divide(w=w * first, p=p)
    case ('explicit shape')
      call divide_first(p, w * first, n)
    case ('no intent')
      call divide_plain(p, w * first)
    case ('mask')
      call divide_where(p, w > first / 4)
    case ('field')
      call divide(p, points%x)
    case ('field section')
      call divide_first(p, points(1:n)%x, n)
    case ('nested field')
      call divide(p, nested%points%x)
    case ('field by keyword')
      call divide(p, w=points%x)
    case ('function')
      call divide(p, add(w, w))
    case ('unknown rank')
      call divide_first(p, add(w, w) + 1, n)
    case ('changed field')
      call double(points%x)
      p(1:n) = p(1:n) / points%x
    case ('whole array')
      call divide(p, w)
    case ('column')
      call divide(p, a(:, 2))
    case ('pointer function')
      call divide(p, find_column(2))
    case ('guarded component')
      select type (any_point)
      type is (series)
        call divide(p, any_point%w(:, 2))
        call double(any_point%w(:, 2))
      end select
    case ('slice')
      call divide(p, w(2:n))
    end select
  end subroutine
end module
