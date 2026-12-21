module source_two_stage
contains
subroutine two_stage(a,b,out,n)
real(8),intent(in)::a(:)
real(8),intent(out)::b(:)
real(8),intent(inout)::out(:)
integer,intent(in)::n
integer::i
do i=-2,n-3
  b(i+3)=a(i+3)+1
enddo
do i=-1,n-3
  out(i+3)=b(i+2)+a(i+3)
enddo
end subroutine
end module
