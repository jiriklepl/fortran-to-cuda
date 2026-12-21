module source_consumer
contains
subroutine consumer(a,b,out,n)
real(8),intent(in)::a(:),b(:)
real(8),intent(out)::out(:)
integer,intent(in)::n
integer::i
do i=-2,n-3
  out(i+3)=a(i+3)+b(i+3)
enddo
end subroutine
end module
