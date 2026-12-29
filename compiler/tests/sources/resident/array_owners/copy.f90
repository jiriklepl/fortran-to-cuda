type(frame) :: copy
allocate(e(2)%s(64,1), copy%s(8,1), source=-5d0)
call fill_plain(e(2)%s, 64)
copy = e(2)%frame
print *, size(copy%s), int(copy%s(1,1))
deallocate(other%s)
allocate(other%s(72,1), source=7d0)
call fill_plain(e(2)%s, 64)
e(2)%frame = other
call increment(e(2)%s, 72)
print *, size(e(2)%s), int(e(2)%s(72,1))
k = 2
associate (a => g(k))
  k = 1
  call fill_plain(g(2)%s, 64)
  copy = a
  print *, int(copy%s(1,1))
end associate
allocate(b(2)%d%s(64,1), source=-5d0)
call fill_plain(b(2)%d%s, 64)
call report(b(2)%d)
contains
subroutine report(item)
  type(frame), intent(in) :: item
  print *, int(item%s(1,1))
end subroutine
