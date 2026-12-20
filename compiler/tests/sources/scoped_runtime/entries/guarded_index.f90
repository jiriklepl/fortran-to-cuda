module source_guarded_index
contains
subroutine guarded_index(a,n,flag,protected)
real(8),intent(inout)::a(:)
integer,intent(in)::n,protected
logical,intent(in)::flag
integer::i
do i=1,n
  if(flag) a(i+protected)=1
enddo
do i=1,n
  a(i)=a(i)+1
enddo
end subroutine
end module
