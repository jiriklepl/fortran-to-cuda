"""What the extraction of a region refuses, and why: the same reason in every run."""
from compiler.scopes.resident_entries import export_resident_entries

# More names than one could be first by chance: the reason names the first in alphabetical order.
NAMES = ["q", "w", "e", "r", "t", "y", "u", "o", "p", "s", "d", "f"]


def reason(tmp_path, module: str, local: str, body: str) -> str:
    """Why the nests of ``body`` in a procedure with these declarations are no entry."""
    source = tmp_path / "input.f90"
    source.write_text(f"""module m
{module}
contains
subroutine step(a, n)
integer, intent(in) :: n
real(8), intent(inout) :: a(n)
integer :: i
{local}
{body}
end subroutine
end module
""")
    rejected, = export_resident_entries([source], ["m::step"], tmp_path / "entries")["rejected"]
    return rejected["reason"]


def test_a_reason_names_the_first_scalar_of_another_owner_in_alphabetical_order(tmp_path):
    body = "do i = 1, n\n" + "".join(f"{name} = a(i)\n" for name in NAMES) + "end do"
    assert reason(tmp_path, "real(8) :: " + ", ".join(NAMES), "", body) == \
        "inline scalar effects must remain in the original owner: m::d"


def test_a_reason_names_the_first_uncertain_local_array_in_alphabetical_order(tmp_path):
    local = "real(8), volatile :: " + ", ".join(f"{name}(2)" for name in NAMES)
    body = "do i = 1, n\n" + "".join(f"{name}(1) = a(i)\n" for name in NAMES) \
        + "a(i) = " + " + ".join(f"{name}(1)" for name in NAMES) + "\nend do"
    assert reason(tmp_path, "", local, body) == "inline private array association is uncertain: m::step::d"

