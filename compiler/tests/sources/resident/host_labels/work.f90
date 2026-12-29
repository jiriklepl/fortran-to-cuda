module work
  implicit none
contains
  subroutine fill(w, n)
    integer, intent(in) :: n
    integer, contiguous, intent(inout) :: w(:)
    integer :: i
    do i = 1, n
      w(i) = 2 + i
    end do
  end subroutine
  subroutine twice(w, n)
    integer, intent(in) :: n
    integer, contiguous, intent(inout) :: w(:)
    integer :: i
    do i = 1, n
      w(i) = 2 * w(i)
    end do
  end subroutine
  subroutine read_one(w, n, jump, total)
    integer, intent(in) :: n
    integer, contiguous, intent(inout) :: w(:)
    logical, intent(in) :: jump
    integer, intent(out) :: total
    integer :: i
    if (jump) go to 80
    call twice(w, n)
    80 do i = 1, n
      total = w(i)
      exit
    end do
  end subroutine
end module
