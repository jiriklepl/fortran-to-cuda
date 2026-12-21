program epoch
  use iso_c_binding
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  call owner%begin_epoch(0_c_int)
  print '(i0)', owner%unclaimed()
  call owner%close()
end program
