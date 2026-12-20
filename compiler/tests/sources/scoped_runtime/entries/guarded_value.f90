module source_guarded_value
contains
subroutine guarded_value(a,n,flag,protected)
real(8),intent(inout)::a(:)
integer,intent(in)::n
logical,intent(in)::flag
real(8),intent(in)::protected
integer::i
do i=1,n
  if(flag) a(i)=protected
enddo
do i=1,n
  a(i)=a(i)+1
enddo
end subroutine
end module
