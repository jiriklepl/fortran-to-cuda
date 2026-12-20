module renamed_math
implicit none
contains

subroutine advance(a,b,n,shift)
real(8),intent(in)::a(:),shift
real(8),intent(out)::b(:)
integer,intent(in)::n
integer::i
real(8)::p(-1:1,2),q
do i=1,n
call tensor(p,i)
call measure(q,p)
b(i)=q
enddo
contains
pure subroutine tensor(g,k)
real(8),intent(out)::g(0:2,2)
integer,intent(in)::k
g(0,1)=a(k)+shift
g(1,1)=a(k)-shift
g(2,1)=a(k)*shift
g(0,2)=2.0_8
g(1,2)=3.0_8
g(2,2)=4.0_8
end subroutine
pure subroutine measure(value,g)
real(8),intent(out)::value
real(8),intent(in)::g(-1:1,2)
real(8),parameter::factor=1.0_8/2
value=dot_product(g(:,1),g(:,2))*factor+determinant(g)
end subroutine
pure function determinant(g) result(value)
real(8),intent(in)::g(3,2)
real(8)::value
value=g(1,1)**2-g(2,1)*g(3,1)
end function
end subroutine

end module
