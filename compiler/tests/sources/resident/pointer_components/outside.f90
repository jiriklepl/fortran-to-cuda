subroutine ext(obj)
  use frames, only: link_type
  type(link_type) :: obj
  obj%f%s(1,1) = 10 * obj%f%s(1,1)
end subroutine
