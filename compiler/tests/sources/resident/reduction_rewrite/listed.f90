module walls
  implicit none
  type point
    real(8) :: flux
  end type
  type face
    type(point), pointer :: points(:)
  end type
  type(face) :: faces(6, 2)
  real(8), allocatable :: plain(:,:)
contains
  real(8) function through() result(total)
    integer :: i, j, k
    total = 0
    !$fort reduction(+: total)
    do j = 1, 2
      do i = 1, 6
        do k = 1, size(faces(i, j)%points)
          total = total + faces(i, j)%points(k)%flux
        end do
      end do
    end do
  end function through

  real(8) function whole() result(total)
    integer :: i, k
    total = 0
    !$fort reduction(+: total)
    do i = 1, size(plain, 2)
      do k = 1, size(plain, 1)
        total = total + plain(k, i)
      end do
    end do
  end function whole
end module walls
