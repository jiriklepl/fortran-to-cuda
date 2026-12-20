module m
contains
  subroutine run(a, n, steps)
    integer n, steps, t
    real(8) a(n)
    do t = 1, steps
      call step(a, n)
    end do
  end subroutine run

  subroutine step(a, n)
    integer n, i
    real(8) a(n)
    call solve(a, n)
    do i = 1, n
      a(i) = 0.5d0 * a(i) + 1
    end do
    call output(a, n)
  end subroutine step

  subroutine outer
    call inner
  contains
    subroutine inner
      call compute
    end subroutine inner
  end subroutine outer
end module m

subroutine compute
end subroutine compute
