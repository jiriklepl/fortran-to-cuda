! kernels
module branch_fusion
contains
  ! kernel
  subroutine entry(a,b,n,flag)
    integer, intent(inout) :: a(:),b(:)
    integer, intent(in) :: n
    logical, intent(in) :: flag
    integer :: i,factor
    do i=1,n
      a(i)=a(i)+1
    end do
    if (flag) then
      do i=1,n
        a(i)=i
      end do
      factor=3
      do i=1,n
        b(i)=a(i)*factor
      end do
    else if (n>2) then
      do i=1,n
        a(i)=2*i
      end do
      factor=5
      do i=1,n
        b(i)=a(i)*factor
      end do
    else
      do i=1,n
        a(i)=3*i
      end do
      do i=1,n
        b(i)=a(i)
      end do
    end if
    do i=1,n
      b(i)=b(i)+1
    end do
  end subroutine
end module
