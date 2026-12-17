"""
Residency directives become calls on the domain; malformed ones are refused.
"""

from textwrap import dedent

import pytest

from compiler.resident.directives import expand_directives


def expand(line):
    """
    Expand the directive `line`, which stands between two statements.

    Return the text that replaced the line, and the records of the directives.
    """
    text, records = expand_directives(
        "  x = 1\n" + line + "\n  y = 2\n", origin="unit"
    )
    assert text.startswith("  x = 1\n")
    assert text.endswith("  y = 2\n")
    return text[len("  x = 1\n") : -len("  y = 2\n")], records


def test_text_without_directives_is_unchanged():
    source = """\
  !$omp parallel do
  ! $fort is not a directive
  a = '!$fort publish'
"""
    assert expand_directives(source) == (source, [])


def test_enter_starts_an_epoch_once_under_its_condition():
    block, records = expand(
        "    !$FORT enter budget(2*1024**3) if(supported() .and. (n > 1)) device(gpu)"
    )
    assert block == (
        """\
    block
      use, intrinsic :: iso_c_binding
      use fort_resident_application, only: resident
      if (.not. resident%active) then
        if (supported() .and. (n > 1)) call resident%begin_epoch(int(gpu, c_int), int(2*1024**3, c_size_t))
      endif
    end block
"""
    )
    assert records == [
        {
            "line": 2,
            "directive": "enter",
            "arrays": [],
            "clauses": {
                "budget": "2*1024**3",
                "if": "supported() .and. (n > 1)",
                "device": "gpu",
            },
        }
    ]
    unconditional, _ = expand("!$fort enter budget(1024)")
    assert (
        """\
  if (.not. resident%active) then
    call resident%begin_epoch(int(0, c_int), int(1024, c_size_t))
"""
        in unconditional
    )

    # Without a budget the domain takes what the device has free.
    assert (
        "    call resident%begin_epoch(int(0, c_int))\n"
        in expand("!$fort enter")[0]
    )


def test_active_tells_the_source_and_host_and_reduction_generate_nothing():
    block, records = expand("    !$fort active(on_device)")
    assert "      on_device = resident%active\n" in block
    assert records[0]["directive"] == "active"
    text, records = expand_directives(
        """\
  do i = 1, n
    !$fort host
    s = s + a(i)
  end do
  !$fort reduction(+: s) private(i)
"""
    )
    assert text == (
        """\
  do i = 1, n
    s = s + a(i)
  end do
"""
    )
    assert [item["directive"] for item in records] == ["host", "reduction"]
    for line, message in (
        ("!$fort host(a)", "Malformed"),
        ("!$fort reduction", "Malformed"),
        ("!$fort reduction(s)", "Malformed"),
        ("!$fort active", "needs a list"),
        ("!$fort active(a, b)", "takes one logical variable"),
    ):
        with pytest.raises(ValueError, match=message):
            expand(line)


def test_leave_close_and_publish_act_on_the_whole_domain():
    assert (
        "if (resident%active) call resident%end_epoch()"
        in expand("!$fort leave")[0]
    )

    # Closing is unconditional: it is also valid when the domain was never
    # entered.
    assert "  call resident%close()\n" in expand("!$fort close")[0]

    assert (
        "if (resident%active) call resident%publish()"
        in expand("!$fort publish")[0]
    )
    assert (
        "if (resident%active .and. (count > 0)) call resident%publish()"
        in expand("!$fort publish if(count > 0)")[0]
    )


def test_a_stay_is_for_a_part_of_the_computation_and_stands_inside_a_longer_one():
    block, records = expand("    !$fort stay if(solvable()) device(gpu)")

    # Whether anything begins is the domain's to decide: it counts the stays
    # that are open.
    assert block == (
        """\
    block
      use, intrinsic :: iso_c_binding
      use fort_resident_application, only: resident
      call resident%begin_stay((solvable()), int(gpu, c_int))
    end block
"""
    )

    assert records == [
        {
            "line": 2,
            "directive": "stay",
            "arrays": [],
            "clauses": {"if": "solvable()", "device": "gpu"},
        }
    ]
    assert (
        "  call resident%begin_stay(.true., int(0, c_int), int(1024, c_size_t))\n"
        in expand("!$fort stay budget(1024)")[0]
    )
    block, records = expand("  !$fort end stay")
    assert "    call resident%end_stay()\n" in block
    assert records[0]["directive"] == "end stay"
    for line, message in (
        ("!$fort end", "Unknown residency directive on line 2: end"),
        ("!$fort end stay if(x)", "Unknown residency directive on line 2: end"),
        ("!$fort stay(a)", "takes no arguments"),
    ):
        with pytest.raises(ValueError, match=message):
            expand(line)


def test_observe_binds_the_named_arrays_and_keeps_their_device_copies():
    block, records = expand("  !$fort observe(U, state%pressure) if(mode == 2)")
    assert block == (
        """\
  block
    use, intrinsic :: iso_c_binding
    use fort_resident_application, only: resident
    integer(c_int64_t) :: fort_observed(2)
    if (resident%active .and. (mode == 2)) then
      fort_observed(1) = resident%bind(U, lbound(U), .true., origin='unit::u')
      fort_observed(2) = resident%bind(state%pressure, lbound(state%pressure), .true., origin='unit::state%pressure')
      call resident%observe(fort_observed)
    endif
  end block
"""
    )
    assert records[0]["arrays"] == ["U", "state%pressure"]


def test_observe_brings_one_field_of_an_array_of_derived_type_back():
    block, records = expand("!$fort observe(points(:)%seen, u) if(ready)")
    assert block == dedent("""\
        block
          use, intrinsic :: iso_c_binding
          use fort_resident_application, only: resident
          integer(c_int64_t) :: fort_observed(1)
          if (resident%active .and. (ready)) then
            fort_observed(1) = resident%bind(u, lbound(u), .true., origin='unit::u')
            call resident%observe(fort_observed)
            if (size(points,kind=c_size_t) > 0) call resident%observe_field(c_loc(points(lbound(points, 1))%seen), size(points,kind=c_size_t))
          endif
        end block
        """)
    assert records[0]["arrays"] == ["points(:)%seen", "u"]
    only_field, _ = expand("!$fort observe(points(:)%seen)")
    assert "fort_observed" not in only_field
    with pytest.raises(ValueError, match="takes array names, not expressions"):
        expand_directives("!$fort release(points(:)%seen)\n")


def test_release_retires_temporaries_without_bringing_them_back():
    block, _ = expand("!$fort release(tmp, work)")
    assert (
        dedent("""\
            if (resident%active) then
                call resident%release(tmp)
                call resident%release(work)
              endif""")
        in block
    )


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("!$fort", "Empty residency directive on line 2"),
        ("!$fort sync", "Unknown residency directive on line 2: sync"),
        ("!$fort enter budget(1) when(x)", "Unsupported clause"),
        ("!$fort enter budget(1) if(a", "Unbalanced parentheses"),
        ("!$fort publish if", "Unsupported clause"),
        ("!$fort leave(a)", "takes no arguments"),
        ("!$fort observe", "needs a list of arrays"),
        ("!$fort observe(a(1:n))", "takes array names, not expressions"),
        ("!$fort release(a+b)", "takes array names, not expressions"),
        ("!$fort publish, if(x)", "Malformed residency directive"),
    ],
)
def test_malformed_directives_are_refused_with_their_line(line, message):
    with pytest.raises(ValueError, match=message):
        expand_directives("  x = 1\n" + line + "\n")
