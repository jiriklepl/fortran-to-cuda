submodule (m) impl
contains
  module subroutine register()
    call ext_set(c_funloc(note))
  end subroutine
end submodule
