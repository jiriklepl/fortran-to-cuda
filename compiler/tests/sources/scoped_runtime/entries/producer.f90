module source_producer
contains
subroutine producer(a,b,n)
real(8),intent(in)::a(:)
real(8),intent(out)::b(:)
integer,intent(in)::n
integer::i
do i=-2,n-3
  b(i+3)=2*a(i+3)+real(i,8)
enddo
end subroutine
end module
