module faces
contains
subroutine entry(u,x,n)
real(8),intent(inout)::u(:)
real(8),intent(in)::x(:)
integer,intent(in)::n
integer::i
do i=1,3
u(i)=x(i)
enddo
do i=n-1,n
u(i)=2*x(i)
enddo
end subroutine
end module
