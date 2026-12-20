module source_inner_loop_scalar
contains
subroutine inner_loop_scalar(a)
integer,intent(inout)::a(:)
integer::i,j,t
do i=1,4
  do j=1,2
    t=i+j
  enddo
  a(i)=t
enddo
end subroutine
end module
