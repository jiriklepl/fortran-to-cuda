module swap
contains
subroutine entry(a,b,n)
integer, intent(inout) :: a(:,:), b(:,:)
integer, intent(in) :: n
integer :: i,j
do i=1,n
  do j=1,n
    a(i,j)=i+j
  end do
end do
do j=1,n
  do i=1,n
    if(i<=j) b(j,i)=abs(-a(j,i))+size(a,1)
  end do
end do
end subroutine
end module
