module frames
  implicit none
  type inner
    real(8), allocatable :: u(:,:,:)
  end type inner
  type frame
    real(8), allocatable :: u(:,:,:), surface(:,:,:,:)
    real(8) :: v(3,8,8)
    real(8), pointer :: factor
    type(inner) :: in
  end type frame
contains
  subroutine fill_whole(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(:,i,j) = 0
      end do
    end do
  end subroutine fill_whole

  subroutine fill_part(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(1:n,i,j) = 0
      end do
    end do
  end subroutine fill_part

  subroutine fill_fixed(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%v(:,i,j) = 0
      end do
    end do
  end subroutine fill_fixed

  subroutine double(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(:,i,j) = 2 * d%u(:,i,j)
      end do
    end do
  end subroutine double

  subroutine copy_in(d, u, n)
    class(frame), intent(inout) :: d
    real(8), intent(in) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(:,i,j) = u(:,i,j)
      end do
    end do
  end subroutine copy_in

  subroutine copy_out(d, u, n)
    class(frame), intent(inout) :: d
    real(8), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        u(:,i,j) = d%u(:,i,j)
      end do
    end do
  end subroutine copy_out

  subroutine fill_nested(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%in%u(:,i,j) = 0
      end do
    end do
  end subroutine fill_nested

  subroutine fill_associate(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    associate (x => d%u)
    do j = 2, n
      do i = 2, n
        x(:,i,j) = 0
      end do
    end do
    end associate
  end subroutine fill_associate

  subroutine fill_type(d, n)
    type(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(:,i,j) = 0
      end do
    end do
  end subroutine fill_type

  subroutine fill_surface(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%surface(:,i,j,1) = -huge(1.0_8)
      end do
    end do
  end subroutine fill_surface

  subroutine fill_constant(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(1:3,i,j) = 0
      end do
    end do
  end subroutine fill_constant

  subroutine fill_plain(u, n)
    real(8), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        u(:,i,j) = 0
      end do
    end do
  end subroutine fill_plain

  subroutine fill_plain_part(u, n)
    real(8), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        u(1:n,i,j) = 0
      end do
    end do
  end subroutine fill_plain_part

  subroutine shift(d, n)
    class(frame), intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(2:n,i,j) = d%u(1:n-1,i,j)
      end do
    end do
  end subroutine shift

  subroutine scale(d, n)
    class(frame), target, intent(inout) :: d
    integer, intent(in) :: n
    integer :: i, j
    do j = 2, n
      do i = 2, n
        d%u(:,i,j) = d%u(:,i,j) * d%factor
      end do
    end do
  end subroutine scale
end module frames
