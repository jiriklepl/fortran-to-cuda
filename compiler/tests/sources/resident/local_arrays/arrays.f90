! Routines whose own array an Entry binds, by the way that the array ends.
module arrays
  implicit none
  logical :: early = .false.
  type box
    real(8), allocatable :: v(:)
  end type
contains
  subroutine divide(p, v)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: v(:)
    integer :: i
    do i = 1, size(p)
      p(i) = p(i) / v(i)
    end do
  end subroutine
  ! As ELMM's fluxes in MomentumDiffusion_4ord_5point.
  subroutine end_allocatable(p, w)
    real(8), contiguous, intent(inout) :: p(:)
    real(8), contiguous, intent(in) :: w(:)
    real(8), allocatable :: v(:)
    integer :: i
    allocate(v(0:size(w)))
    do i = 1, size(w)
      v(i) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i)
    end do
  end subroutine
  subroutine end_assigned(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine end_automatic(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(size(w))
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine end_fixed(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(24)
    v = 2 * w
    call divide(p, v)
  contains
    subroutine idle()
    end subroutine
  end subroutine
  subroutine end_block(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    block
      real(8) :: v(size(w))
      v = 2 * w
      call divide(p, v)
    end block
  end subroutine
  subroutine end_exit(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    integer :: k
    do k = 1, 2
      block
        real(8) :: v(size(w))
        v = 2 * w
        call divide(p, v)
        if (early) then
          exit
        end if
      end block
    end do
  end subroutine
  ! The READ leaves the BLOCK only if it fails.
  subroutine end_unless_error(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    character :: digit = '3'
    integer :: k
    block
      real(8) :: v(size(w))
      v = 2 * w
      call double(v)
      if (early) read (digit, *, err=10) k
      call divide(p, v)
    end block
    10 continue
  end subroutine
  subroutine end_object(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(box) :: b
    integer :: i
    allocate(b%v(size(w)))
    do i = 1, size(w)
      b%v(i) = 2 * w(i)
    end do
    call divide(p, b%v)
  end subroutine
  ! Not selected: its caller sees to the array.
  subroutine hand_on(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    allocate(v(size(w)))
    call copy(v, w)
    call divide(p, v)
  end subroutine
  subroutine copy(v, w)
    real(8), intent(out) :: v(:)
    real(8), intent(in) :: w(:)
    integer :: i
    do i = 1, size(w)
      v(i) = 2 * w(i)
    end do
  end subroutine
  subroutine return_early(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    if (early) return
    p = p + v
  end subroutine
  subroutine return_in_branch(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    if (early) then
      return
    end if
    p = p + v
  end subroutine
  subroutine return_after_read(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(size(w))
    v = 2 * w
    call double(v)
    if (v(1) > 0) return
    p = p + v
  end subroutine
  subroutine double(v)
    real(8), intent(inout) :: v(:)
    integer :: i
    do i = 1, size(v)
      v(i) = 2 * v(i)
    end do
  end subroutine
  subroutine keep_saved(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), save :: v(24)
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine free_array(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    deallocate(v)
  end subroutine
  subroutine free_paired(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:, :, :)
    integer :: i
    allocate(v(size(w), 1, 1))
    do i = 1, size(w)
      v(i, 1, 1) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i, 1, 1)
    end do
    deallocate(v)
  end subroutine
end module
