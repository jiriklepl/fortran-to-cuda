module source_guarded_condition
contains
subroutine guarded_condition(a,run,n)
real(8),intent(inout)::a(:)
integer,intent(in)::run,n
integer::i
if(run>0) then
  do i=1,3
    a(i+n)=a(i)
  enddo
endif
end subroutine
end module
