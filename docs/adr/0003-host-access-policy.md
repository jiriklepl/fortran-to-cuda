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

**Exceptions.** ELMM master needs three more cases to stay precise: the `associated` guards for callbacks,
Receiver types of type-bound calls and targets of procedure pointers. Other precision needs
a [protected run](0002-protected-elmm-runs.md) that loses coverage or gains a transfer without it.
