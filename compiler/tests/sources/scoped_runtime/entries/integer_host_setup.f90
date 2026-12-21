module source_integer_host_setup
contains
subroutine integer_host_setup(a,b,n,limit)
real(8),intent(inout)::a(:),b(:)
integer,intent(in)::n,limit
integer::i,last
do i=1,n
  a(i)=real(i,8)
enddo
last=limit
do i=2,last
  b(i)=a(i-1)+3
enddo
end subroutine
end module
