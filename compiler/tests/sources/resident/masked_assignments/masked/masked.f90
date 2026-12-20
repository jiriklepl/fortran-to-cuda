module masked
implicit none
real(8), allocatable :: q(:,:,:)
integer, allocatable :: kind_of_cell(:,:,:)
real(8) :: reference = 0.25d0
contains
subroutine step()
integer :: i, j, k
do k = 1, size(q, 3)
  do j = 1, size(q, 2)
    do i = 1, size(q, 1)
      q(i, j, k) = 0.5d0 * q(i, j, k) + 1
    end do
  end do
end do
where (kind_of_cell(1:4, :, :) > 0) q(1:4, :, :) = reference
end subroutine
end module
