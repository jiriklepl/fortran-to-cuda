module work
  implicit none
  type cell
    real(8) :: x
  end type
contains
  subroutine fill(x,n)
    integer :: n,i
    real(8) :: x(:)
    do i=1,n
      x(i) = 2+i
    end do
  end subroutine
  subroutine pack_values(x,n)
    integer :: n,i
    real(8), contiguous :: x(:)
    do i=1,n
      x(i) = 2+i
    end do
  end subroutine
  subroutine double(x,n)
    integer :: n,i
    real(8) :: x(:)
    do i=1,n
      x(i) = 2*x(i)
    end do
  end subroutine
  subroutine look(x,total)
    class(*) :: x(:)
    real(8) :: total
    select type (a => x)
    type is (real(8))
      total = a(1)
    end select
  end subroutine
  subroutine section(x,total)
    class(*) :: x(:)
    real(8) :: total
    select type (x)
    type is (real(8))
      total = sum(x(1:2))
    end select
  end subroutine
  subroutine change(x)
    class(*) :: x(:)
    select type (a => x)
    type is (real(8))
      a(1) = 7
    end select
  end subroutine
  subroutine through_pointer(w,total)
    real(8), target :: w(:)
    class(*), pointer :: p(:)
    real(8) :: total
    p => w
    call fill(w,64)
    select type (a => p)
    type is (real(8))
      total = a(1)
    end select
  end subroutine
  subroutine pass(x)
    class(*) :: x(:)
    select type (a => x)
    type is (real(8))
      call fill(a,64)
    end select
  end subroutine
  subroutine fill_and_read(x,total)
    class(*) :: x(:)
    real(8) :: total
    select type (a => x)
    type is (real(8))
      call fill(a,64)
      total = a(1)
    end select
  end subroutine
  subroutine stride(x)
    real(8) :: a(32)
    class(*) :: x(:)
    select type (a => x)
    type is (real(8))
      call pack_values(a,32)
    end select
  end subroutine
  subroutine field(total)
    class(cell), allocatable :: poly(:)
    real(8) :: total
    allocate(cell :: poly(64))
    poly%x = -3
    call pack_values(poly%x,64)
    total = poly(1)%x+poly(2)%x
  end subroutine
  subroutine run(w)
    real(8) :: w(64), total
    call fill(w,64)
    call look(w,total)
    print *, int(total)
    w(1) = -5
    call fill(w,64)
    call section(w,total)
    print *, int(total)
    w(1) = -5
    call fill(w,64)
    call change(w)
    call double(w,64)
    print *, int(w(1)+w(2))
    w(1) = -5
    call through_pointer(w,total)
    print *, int(total)
    w(1) = -5
    call fill_and_read(w,total)
    print *, int(total)
    w(1) = -5
    call pass(w)
    print *, int(w(1))
    w(3) = -5
    call stride(w(1:64:2))
    print *, int(w(3))
  end subroutine
end module
