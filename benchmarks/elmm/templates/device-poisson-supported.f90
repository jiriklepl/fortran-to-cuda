
  ! Whether the device solver can stand in for PoisFFT: a uniform grid, the second or the fourth order, and
  ! on each pair of faces periodic conditions or Neumann conditions of a staggered grid.
  logical function DevicePoissonSupported() result(supported)
    supported = gridtype == GRID_UNIFORM .and. explicit_diffusion .and. &
                pressure_solution%poisson_solver == POISSON_SOLVER_POISFFT .and. &
                (discretization_order == 2 .or. discretization_order == 4) .and. &
                min(Prnx,Prny,Prnz) >= 2
    supported = supported .and. all(PoissonBtype == 0 .or. PoissonBtype == 4)
    supported = supported .and. all(PoissonBtype(1:6:2) == PoissonBtype(2:6:2))
  end function
