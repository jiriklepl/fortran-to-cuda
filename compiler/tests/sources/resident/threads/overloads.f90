! Routines that share generic names, operators or assignment, each with an automatic array.
module columns
implicit none
type :: pair
  real(8) :: a(2) = 0
contains
  procedure :: fill_row
  procedure :: fill_table
  procedure :: shift => shift_pair
  generic :: fill => fill_row, fill_table
  generic :: operator(-) => shift
end type
type, extends(pair) :: wide
contains
  procedure :: shift => shift_wide
end type
type :: held
  real(8) :: a(2) = 0
contains
  procedure :: copy_held
  generic :: assignment(=) => copy_held
end type
type :: box
  type(held) :: inside
end type
interface norm
  module procedure norm, norm_table, norm_pair
end interface
interface pair
  module procedure make_pair
end interface
interface sqrt
  module procedure root_pair
end interface
interface operator(+)
  module procedure add_pairs
end interface
interface operator(.largest.)
  module procedure largest_row, largest_table
end interface
interface assignment(=)
  module procedure set_scalar, set_row
end interface
contains
subroutine fill_row(self, q)
class(pair), intent(inout) :: self
real(8), intent(in) :: q(:)
real(8) :: f(size(q))
integer :: k
do k = 1, size(q)
  f(k) = 2*q(k)
end do
self%a = sum(f)
end subroutine
subroutine fill_table(self, q)
class(pair), intent(inout) :: self
real(8), intent(in) :: q(:,:)
real(8) :: f(size(q,1))
integer :: k
do k = 1, size(q,1)
  f(k) = 2*q(k,1)
end do
self%a = sum(f)
end subroutine
real(8) function shift_pair(self, by) result(total)
class(pair), intent(in) :: self
real(8), intent(in) :: by
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(self%a)
  f(k) = self%a(k) - by
end do
total = sum(f)
end function
real(8) function shift_wide(self, by) result(total)
class(wide), intent(in) :: self
real(8), intent(in) :: by
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(self%a)
  f(k) = self%a(k) + by
end do
total = sum(f)
end function
subroutine copy_held(self, other)
class(held), intent(inout) :: self
type(held), intent(in) :: other
real(8) :: f(size(other%a))
integer :: k
do k = 1, size(other%a)
  f(k) = 2*other%a(k)
end do
self%a = f
end subroutine
! The type of these two results stands before FUNCTION.
real(8) function norm(q)
real(8), intent(in) :: q(:)
real(8) :: f(size(q))
integer :: k
do k = 1, size(q)
  f(k) = 2*q(k)
end do
norm = sum(f)
end function
type(pair) function make_pair(n)
integer, intent(in) :: n
real(8) :: f(n)
integer :: k
do k = 1, n
  f(k) = 2*k
end do
make_pair%a = sum(f)
end function
real(8) function norm_table(q) result(total)
real(8), intent(in) :: q(:,:)
real(8) :: f(size(q,1))
integer :: k
do k = 1, size(q,1)
  f(k) = 2*q(k,1)
end do
total = sum(f)
end function
real(8) function norm_pair(one) result(total)
type(pair), intent(in) :: one
real(8) :: f(size(one%a))
integer :: k
do k = 1, size(one%a)
  f(k) = 2*one%a(k)
end do
total = sum(f)
end function
function root_pair(one) result(root)
type(pair), intent(in) :: one
type(pair) :: root
real(8) :: f(size(one%a))
integer :: k
do k = 1, size(one%a)
  f(k) = 2*one%a(k)
end do
root%a = f
end function
function add_pairs(one, other) result(total)
type(pair), intent(in) :: one, other
type(pair) :: total
real(8) :: f(size(one%a))
integer :: k
do k = 1, size(one%a)
  f(k) = one%a(k) + other%a(k)
end do
total%a = f
end function
real(8) function largest_row(q) result(found)
real(8), intent(in) :: q(:)
real(8) :: f(size(q))
integer :: k
do k = 1, size(q)
  f(k) = 2*q(k)
end do
found = maxval(f)
end function
real(8) function largest_table(q) result(found)
real(8), intent(in) :: q(:,:)
real(8) :: f(size(q,1))
integer :: k
do k = 1, size(q,1)
  f(k) = 2*q(k,1)
end do
found = maxval(f)
end function
subroutine set_scalar(one, value)
type(pair), intent(inout) :: one
real(8), intent(in) :: value
real(8) :: f(size(one%a))
integer :: k
do k = 1, size(one%a)
  f(k) = 2*value
end do
one%a = f
end subroutine
subroutine set_row(one, values)
type(pair), intent(inout) :: one
real(8), intent(in) :: values(:)
real(8) :: f(size(values))
integer :: k
do k = 1, size(values)
  f(k) = 2*values(k)
end do
one%a = f(:2)
end subroutine
! Runs what it is handed.
subroutine run(work, q)
procedure(norm) :: work
real(8), contiguous, intent(inout) :: q(:)
q(1) = work(q)
end subroutine
end module
