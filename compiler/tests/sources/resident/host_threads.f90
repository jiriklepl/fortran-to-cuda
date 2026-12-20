
program test
  use iso_c_binding
  use omp_lib
  use fort_resident_domain
  implicit none
  interface
    integer(c_int) function available() bind(C)
      import c_int
    end function
  end interface
  type(resident_domain) :: owner
  integer :: round
  if (available()==0) stop 77
  call omp_set_num_threads(4)
  do round=1,2
    call owner%begin_epoch(0_c_int,1048576_c_size_t)
    print '(a,i0)', 'inside ', omp_get_max_threads()
    call owner%end_epoch()
    print '(a,i0)', 'outside ', omp_get_max_threads()
  enddo
  ! An epoch during which the host still does its parallel work keeps the team.
  call owner%begin_epoch(0_c_int,1048576_c_size_t,keep_team=.true.)
  print '(a,i0)', 'kept ', omp_get_max_threads()
  call owner%end_epoch()
  call owner%at_close(told)
  call owner%at_close(told)
  ! A stay that is not wanted begins nothing, and its end ends nothing.
  call owner%begin_stay(.false.,0_c_int)
  print '(a,l1)', 'unwanted ', owner%active
  call owner%end_stay()
  ! A stay inside a stay lasts as long as the outer one, which keeps the team.
  call owner%begin_stay(.true.,0_c_int)
  call owner%begin_stay(.false.,0_c_int)
  call owner%end_stay()
  print '(a,l1,1x,i0)', 'inner ', owner%active, omp_get_max_threads()
  call owner%end_stay()
  print '(a,l1)', 'after ', owner%active
  ! Inside an epoch that something else began, a stay neither begins nor ends anything.
  call owner%begin_epoch(0_c_int)
  call owner%begin_stay(.true.,0_c_int)
  call owner%end_stay()
  print '(a,l1)', 'epoch ', owner%active
  call owner%close()
contains
  subroutine told(domain)
    class(resident_domain), intent(inout) :: domain
    print '(a,l1)', 'closing ', domain%active
  end subroutine
end program
