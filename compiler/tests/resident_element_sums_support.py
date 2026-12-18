"""
A nest that sums into the elements of a profile while it moves values between
planes: the sources of its tests.
"""

from textwrap import dedent

# Every other plane gives a part of each element to the plane above and adds the
# parts to its element of the profile; the planes between follow.
# A part is half of a small multiple of a half, of a quarter in the next call
# and so on: every sum of them is exact, so that no order of a sum shows.
SUMS = dedent("""\
    module sums
    implicit none
    integer :: n
    contains
    subroutine exchange(profile, flux, field)
    real(8), contiguous, intent(inout) :: profile(0:), field(:,:,:)
    real(8), contiguous, intent(in) :: flux(:,:,:)
    integer :: i, j, k, l
    real(8) :: part
    do l = 0, 1
    !$fort reduction(+: profile)
    do k = 1 + l, n - 1, 2
    do j = 1, n
    do i = 1, n
    if (flux(i,j,k) > 0) then
    part = flux(i,j,k) * field(i,j,k)
    profile(k) = profile(k) + part
    field(i,j,k) = field(i,j,k) - part
    field(i,j,k+1) = field(i,j,k+1) + part
    end if
    enddo
    enddo
    enddo
    enddo
    end subroutine
    end module
    """)

MAIN = dedent("""\
    program summing
    use sums
    implicit none
    real(8), allocatable :: profile(:), flux(:,:,:), field(:,:,:)
    integer :: i, j, k, size_of_call(4), call_number
    allocate(profile(0:16), flux(16,16,16), field(16,16,16))
    profile = 0
    do k = 1, 16
    do j = 1, 16
    do i = 1, 16
    field(i,j,k) = 0.5d0 * mod(i + 2 * j + 3 * k, 7)
    flux(i,j,k) = 0.5d0 * (mod(i * j + k, 3) - 1)
    enddo
    enddo
    enddo
    ! The second call needs more partial sums than the first one left, the others fewer.
    size_of_call = [10, 14, 6, 14]
    !$fort enter
    do call_number = 1, 4
    n = size_of_call(call_number)
    call exchange(profile, flux, field)
    !$fort observe(profile)
    print '(a,i0,*(1x,f0.10))', 'profile ', n, profile
    enddo
    !$fort leave
    print '(a,*(1x,f0.10))', 'planes', (sum(field(:,:,k)), k = 1, 16)
    !$fort close
    end program
    """)
