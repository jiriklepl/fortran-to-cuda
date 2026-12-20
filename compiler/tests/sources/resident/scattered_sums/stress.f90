module params
implicit none
integer, parameter :: knd = 8
end module

module grid
use params
implicit none
integer :: nz = 6
real(knd), allocatable :: dz(:)
end module

module profiles
use params
implicit none
type profile_set
  real(knd), allocatable :: uwsgs(:), vwsgs(:)
end type
type(profile_set) :: current_profiles
end module

module wall
use params
implicit none
type wmpoint
  integer :: xi, yj

  ! The level of the point.
  integer :: zk
  real(knd) :: fluxp, fluxm
end type
type(wmpoint), allocatable, target :: lower(:), upper(:)
end module

module kernels
use params
use grid
use profiles, only: current_profiles
use wall, only: lower, upper
implicit none
contains
subroutine stress_profiles()
integer :: k, l
do l = 1, size(lower)
  k = lower(l)%zk
  current_profiles%uwsgs(k-1) = current_profiles%uwsgs(k-1) + lower(l)%fluxp * dz(k)
end do
do l = 1, size(upper)
  k = upper(l)%zk
  current_profiles%uwsgs(k) = current_profiles%uwsgs(k) + upper(l)%fluxm * dz(k)
end do
end subroutine
end module
