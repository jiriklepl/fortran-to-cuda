
program test
  use iso_c_binding
  use fort_resident_domain
  implicit none
  interface
    integer(c_int) function available() bind(C)
      import c_int
    end function
    integer(c_long_long) function free_now() bind(C)
      import c_long_long
    end function
  end interface
  type(resident_domain) :: derived, stated
  if (available()==0) stop 77
  call derived%begin_epoch(0_c_int)
  print '(a,i0)', 'derived ', derived%unclaimed()
  print '(a,i0)', 'free ', free_now()
  call derived%close()
  call stated%begin_epoch(0_c_int, 1048576_c_size_t)
  print '(a,i0)', 'stated ', stated%unclaimed()
  call stated%close()
end program
