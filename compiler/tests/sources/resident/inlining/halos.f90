module halos
  implicit none
  integer, parameter :: knd = kind(1.0d0)
  integer :: unx, vnx
contains
  subroutine edge(a, component)
    real(knd), intent(inout) :: a(-1:)
    integer, intent(in) :: component
    integer :: i, n

    if (component==1) then
      n = unx
    else
      n = vnx
    end if
    ! what the field's own cells hold, doubled
    do i = 1, n
      a(i) = 2 * a(i)
    end do
  end subroutine edge

  subroutine both(u, v, w)
    real(knd), intent(inout) :: u(-1:), v(-1:), w(0:)
    integer :: i
    call edge(u, 1)
    call edge(v, 2)   ! the other component
    do i = 1, vnx
      w(i) = u(i) + v(i)
    end do
  end subroutine both
end module halos
