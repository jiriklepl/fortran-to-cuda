module frames
  implicit none
  type staggered
  contains
    procedure :: SetRest => staggered_setrest
  end type
  type surface
  contains
    procedure, pass(d) :: SetRest => surface_setrest
  end type
  type vtk
  contains
    procedure, nopass :: SetRest => vtk_setrest
  end type
  integer :: counts(8)
contains
  subroutine by_keyword(d, scalar)
    type(staggered) :: d
    real :: scalar(:,:,:,:)
    call d%SetRest(Num_Scalars = size(scalar,4))
  end subroutine
  subroutine by_position(d, scalar)
    type(staggered) :: d
    real :: scalar(:,:,:,:)
    call d%SetRest(size(scalar,4))
  end subroutine
  subroutine staggered_setrest(d, num_scalars)
    class(staggered) :: d
    integer :: num_scalars, i
    do i = 1, size(counts)
      counts(i) = num_scalars
    end do
  end subroutine
  subroutine surface_setrest(num_of_scalars, d)
    class(surface) :: d
    integer :: num_of_scalars, i
    do i = 1, size(counts)
      counts(i) = num_of_scalars
    end do
  end subroutine
  subroutine vtk_setrest(num_of_scalars)
    integer :: num_of_scalars, i
    do i = 1, size(counts)
      counts(i) = num_of_scalars
    end do
  end subroutine
end module
