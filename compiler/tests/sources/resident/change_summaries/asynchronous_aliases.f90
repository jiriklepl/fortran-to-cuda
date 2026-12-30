module expose
  integer :: sensor(1) = [1]
end module
module relay
  use expose, only: x => sensor
  asynchronous :: x
end module
module forwarded
  use relay
  use expose, only: y => sensor
  integer :: other
end module
module hidden
  use relay
  private
end module
module independent
  integer :: sensor(1) = [1]
end module
module m
contains
  integer function width()
    use forwarded, only: y
    use expose, only: sensor
    width = sum(sensor)
  end function
  integer function restricted()
    use forwarded, only: other
    use hidden
    use expose
    restricted = sum(sensor)
  end function
  integer function unrelated()
    use forwarded
    use independent
    unrelated = sum(sensor)
  end function
  integer function local()
    use forwarded
    integer :: sensor(1)
    sensor = 1
    local = sum(sensor)
  end function
end module
