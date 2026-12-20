module filters
  implicit none
  integer, parameter :: knd = kind(1.0)
  integer :: Btype(6) = 0
contains

  logical function OpenBoundary(b)
    integer, intent(in) :: b
    OpenBoundary = b == 1
  end function

  subroutine Filter3ord(U, Utype, dir, elig)
    real(knd), dimension(-2:,-2:,-2:), intent(inout)  :: U
    integer, dimension(-2:,-2:,-2:), intent(in)  :: Utype
    integer, intent(in) :: dir
    real(knd), dimension(-2:,-2:,-2:), intent(in), optional :: elig
    real(knd), parameter :: w1 = 9._knd/32, w3 = -1._knd/32
    integer :: i, j, k, n(3)
    logical :: open_lo, open_hi
    real(knd) :: tmp(-2:ubound(U,dir))
    logical :: act(-2:ubound(U,dir)), el(-2:ubound(U,dir))

    n = ubound(U) - 3
    open_lo = OpenBoundary(Btype(2*dir-1))
    open_hi = OpenBoundary(Btype(2*dir))
    if (dir==1) then
      !$omp parallel do private(i, j, k, tmp, act, el) schedule(runtime)
      do k = 1, n(3)
       do j = 1, n(2)
         tmp = U(:,j,k)
         act = Utype(:,j,k) <= 0
         el = .true.
         if (present(elig)) el = btest(nint(elig(:,j,k)), dir-1)
         call FilterLine(U(:,j,k), tmp, act, el)
       end do
      end do
      !$omp end parallel do
    else
      !$omp parallel do private(i, j, k, tmp, act, el) schedule(runtime)
      do j = 1, n(2)
       do i = 1, n(1)
         tmp = U(i,j,:)
         act = Utype(i,j,:) <= 0
         el = .true.
         if (present(elig)) el = btest(nint(elig(i,j,:)), dir-1)
         call FilterLine(U(i,j,:), tmp, act, el)
       end do
      end do
      !$omp end parallel do
    end if

  contains

    subroutine FilterLine(line, tmp, act, el)
      real(knd), intent(inout) :: line(-2:)
      real(knd), intent(in) :: tmp(-2:)
      logical, intent(inout) :: act(-2:)
      logical, intent(in) :: el(-2:)
      integer :: m
      real(knd) :: d

      if (.not. open_lo) act(-2:0) = .false.
      if (.not. open_hi) act(n(dir)+1:) = .false.
      do m = 1, n(dir)
        if (.not. act(m) .or. .not. el(m)) cycle
        d = 0
        if (act(m-1)) then
          if (el(m-1)) d = d + w1 * (tmp(m-1) - tmp(m))
          if (act(m-2) .and. act(m-3) .and. el(m-3)) d = d + w3 * (tmp(m-3) - tmp(m))
        end if
        if (act(m+1)) then
          if (el(m+1)) d = d + w1 * (tmp(m+1) - tmp(m))
          if (act(m+2) .and. act(m+3) .and. el(m+3)) d = d + w3 * (tmp(m+3) - tmp(m))
        end if
        line(m) = tmp(m) + d
      end do
    end subroutine FilterLine

  end subroutine Filter3ord

  subroutine FilterEligibility(E, T)
    real(knd), dimension(-2:,-2:,-2:), intent(out) :: E
    integer, dimension(-2:,-2:,-2:), intent(in) :: T
    integer :: i, j, k, d, m, c, bits, n(3), lo(3), hi(3), q(3)
    logical :: open_lo(3), open_hi(3), full

    n = ubound(E) - 3
    do d = 1, 3
      open_lo(d) = OpenBoundary(Btype(2*d-1))
      open_hi(d) = OpenBoundary(Btype(2*d))
    end do
    lo = merge(-2, 1, open_lo)
    hi = merge(n + 3, n, open_hi)

    E = 0
    !$omp parallel do private(i, j, k, d, m, c, bits, q, full) schedule(runtime)
    do k = 1, n(3)
      do j = 1, n(2)
        do i = 1, n(1)
          bits = 0
          do d = 1, 3
            full = .true.
            q = [i, j, k]
            c = q(d)
            do m = c - 3, c + 3
              q(d) = m
              if (m < lo(d) .or. m > hi(d)) then
                full = .false.
              else if (T(q(1),q(2),q(3)) > 0) then
                full = .false.
              end if
            end do
            if (full) bits = ibset(bits, d-1)
          end do
          E(i,j,k) = bits
        end do
      end do
    end do
    !$omp end parallel do
  end subroutine FilterEligibility
end module filters
