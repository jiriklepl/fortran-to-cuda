program main
  use work
  implicit none
  integer, parameter :: n = 64
  integer :: w(n), total, pass, k
  logical :: jump
  character :: text
  jump = command_argument_count() > 0
  text = merge('x', '1', jump)
  w = -1
  !$fort enter
  pass = 1
  call fill(w, n)
  if (jump) goto 10
  call twice(w, n)
  10 total = w(1)
  print '(i0)', total
  if (pass == 1) then
    pass = 2
    call twice(w, n)
    goto 10
  end if

  pass = 1
  call fill(w, n)
  go to (20), merge(1, 2, jump)
  call twice(w, n)
  20 w(1) = w(1) + 1
  call twice(w, n)
  if (pass == 1) then
    pass = 2
    goto 20
  end if
  print '(i0)', w(1)

  call fill(w, n)
  read(text, *, err=30) k
  call twice(w, n)
  30 if (w(1) == 3) then
    print '(i0)', 3
  else
    print '(i0)', 6
  end if

  call fill(w, n)
  if (jump) goto 40
  call twice(w, n)
  40 select case (w(1))
  case (3)
    print '(i0)', 3
  case (6)
    print '(i0)', 6
  end select

  call fill(w, n)
  if (jump) goto 50
  call twice(w, n)
  50 where (w == 3)
    w = 7
  end where
  call twice(w, n)
  print '(i0)', w(1)

  call fill(w, n)
  if (jump) goto 60
  call twice(w, n)
  60 continue
  total = w(1)
  print '(i0)', total

  call fill(w, n)
  call read_one(w, n, jump, total)
  !$fort leave
  print '(i0)', total
  !$fort close
end program
