module frames
  implicit none
  type frame
    real(8), allocatable :: s(:,:)
  end type
  type holder
    real(8), pointer :: p(:,:) => null()
  end type
  type link_type
    type(frame), pointer :: f => null()
  end type
  type(link_type) :: link
  type(frame), target :: d, other
  type(holder) :: one, h(2)
contains
  subroutine fill_s(d,n)
    type(frame) :: d
    integer :: n,i
    do i=1,n
      d%s(i,1) = 2
    end do
  end subroutine
  subroutine increment(d,n)
    type(frame) :: d
    integer :: n,i
    do i=1,n
      d%s(i,1) = d%s(i,1) + 1
    end do
  end subroutine
  subroutine run()
    one%p => d%s
    call fill_s(d,64)
    print *, int(one%p(1,1))
    one%p(1,1) = 7
    call increment(d,64)
    print *, int(one%p(1,1))
    one%p => other%s
    call fill_s(d,64)
    print *, int(one%p(1,1))
    one%p => d%s
    print *, int(one%p(1,1))
    nullify(one%p)
    if (associated(one%p)) print *, int(one%p(1,1))

    h(2)%p => d%s
    d%s(1,1) = -5
    call fill_s(d,64)
    print *, int(h(2)%p(1,1))
    h(2)%p(1,1) = 7
    call increment(d,64)
    print *, int(h(2)%p(1,1))

    link%f => d
    call fill_s(d,64)
    call ext(link)
    call increment(d,64)
    print *, int(d%s(1,1))
  end subroutine
end module
