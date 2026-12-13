!> The solid body of the sphere case: ELMM calls this procedure from InitSolidBodies where it is built with
!! CUSTOMSB defined, as `scons customSB=yes SB=<file>` builds it. The sphere is that of sphere.conf in the
!! directory of the run, a namelist:
!!
!!     &sphere
!!       centre = 2, 2, 2
!!       radius = 0.5
!!       z0 = 0
!!     /
!!
!! (z0, the roughness length of its wall law, is 0 by default: a smooth wall). Without sphere.conf there is no
!! body, and a case runs as it would without CUSTOMSB.
subroutine CustomSolidBodies
  use Kinds, only: knd
  use Stop_procedures, only: error_stop
  use GeometricShapes, only: SphereShape => Sphere
  use SolidBodies, only: AddSolidBody, SolidBody

  implicit none

  real(knd) :: centre(3), radius, z0
  integer :: unit, io
  logical :: exists
  namelist /sphere/ centre, radius, z0

  inquire(file="sphere.conf", exist=exists)
  if (.not. exists) return

  centre = 0
  radius = 0
  z0 = 0
  open(newunit=unit, file="sphere.conf", status="old", action="read")
  read(unit, nml=sphere, iostat=io)
  close(unit)
  if (io /= 0 .or. radius <= 0 .or. z0 < 0) &
    call error_stop("Error, sphere.conf must give the namelist sphere with a positive radius and z0 >= 0.")

  call AddSolidBody(SolidBody(SphereShape(xc=centre(1), yc=centre(2), zc=centre(3), r=radius), z0=z0))
end subroutine CustomSolidBodies
