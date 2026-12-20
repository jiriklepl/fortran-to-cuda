module source_guarded_host
contains
subroutine guarded_host(a,n,flag,protected)
real(8),intent(inout)::a(:)
integer,intent(in)::n,protected
logical,intent(in)::flag
integer::i
if(flag) then
  do i=1,protected
    a(i)=1
  enddo
endif
do i=1,n
  a(i)=a(i)+1
enddo
end subroutine
end module
