# Host access is precise only for plain statements

[Host access](../residency.md#host-access) that is too narrow gives wrong results silently. Access that is
too wide only costs a transfer. It also produced more issues than any other decision (41 of 187),
since each fix added precision for one more form. So FTC names single arrays only where it understands
the whole statement.

| Statement | Access |
| --- | --- |
| Assignment, condition, loop, `ALLOCATE`, `DEALLOCATE`, `MOVE_ALLOC`, or a call whose targets and arguments are known | The arrays it reads or changes |
| Anything else | Publish all values |
| Anything else that may enter an Entry again or free storage that the domain keeps | End the epoch |

**Exceptions.** ELMM master needs five more cases to stay precise: the `associated` guards for callbacks,
Receiver types of type-bound calls, targets of procedure pointers and these two:

- **Objects passed by C address** — `SaveBuffers(c_loc(Dnp))` uses only the arrays of `Dnp`, also on a thread that gets
  `c_funloc(SaveBuffers)`. Otherwise the Nests that fill frames stay on the host. `TFrameDomain_DoSave`,
  `TSurfaceFrameDomain_DoSave` and `TStaggeredFrameDomain_DoSave` save frames this way.
- **Local arrays** — FTC releases an array before its storage ends with its Routine or `BLOCK`, and the epoch goes on.
  `MomentumDiffusion_4ord_5point` (`Fl`) and `Profiles_Save` (`sssgs`) need this in the time loop.

Other precision needs a [protected run](0002-protected-elmm-runs.md) that loses coverage or gains a transfer without it.
