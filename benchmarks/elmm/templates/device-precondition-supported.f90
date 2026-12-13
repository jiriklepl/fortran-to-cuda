
  ! Whether the device solver can stand in for the PoisFFT solve of the masked projection's preconditioner: the
  ! conditions of DevicePoissonSupported (device-poisson-supported.f90) but the one on the projection's solver,
  ! which is the masked one wherever the preconditioner runs.
  logical function DevicePreconditionSupported() result(supported)
    supported = gridtype == GRID_UNIFORM .and. explicit_diffusion .and. &
                (discretization_order == 2 .or. discretization_order == 4) .and. &
                min(Prnx,Prny,Prnz) >= 2
    supported = supported .and. all(PoissonBtype == 0 .or. PoissonBtype == 4)
    supported = supported .and. all(PoissonBtype(1:6:2) == PoissonBtype(2:6:2))
  end function
