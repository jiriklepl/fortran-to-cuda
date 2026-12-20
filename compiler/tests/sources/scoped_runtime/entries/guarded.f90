module source_guarded
contains
subroutine guarded(a,n,m)
real(8),intent(inout)::a(:,:)
integer,intent(in)::n,m
integer::i,j
do j=1,n
  do i=1,m
    a(i,j)=a(i,j)+1
  enddo
enddo
end subroutine
end module
