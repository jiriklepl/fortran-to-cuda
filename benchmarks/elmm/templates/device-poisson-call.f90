          ! The device solver where it can stand in for PoisFFT and the fields are on the device.
          block
            use fort_resident_application, only: resident
            use poisson_solver_resident, only: poisson_solver_resident_solve
            if (resident%active .and. DevicePoissonSupported()) then
              call poisson_solver_resident_solve(resident, Phi, RHS, &
                  real([gxmax-gxmin, gymax-gymin, gzmax-gzmin], kind(1.d0)), PoissonBtype, discretization_order)
            else
{original}
            end if
          end block
