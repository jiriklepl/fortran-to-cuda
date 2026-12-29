"""Small saved preparations for the ELMM comparison command."""

import json
from textwrap import dedent, indent

import pytest
from elmm_expectations import Expectation, check_expectations

SWEEP = Expectation("m::sweep", "m.f90", 1, 5, ("i", "j", "k"), "s")

SOURCE = dedent("""\
    do k = 1, n
      do j = 1, n
        do i = 1, n
          s = max(s, abs(p-x(i,j,k)))
          x(i,j,k) = p
        end do
      end do
    end do
    """)

UPDATE = SOURCE.replace("      s = max(s, abs(p-x(i,j,k)))\n", "")


class Preparation:
    """Save each Entry with the spans and schedules of its Nests."""

    def __init__(self, folder, original=SOURCE):
        self.folder = folder
        self.original = folder / "m.f90"
        self.original.write_text(original)
        self.rewritten = folder / "123456789abc_m.f90"
        self.rewritten.touch()
        self.entries = []
        self.packages = folder / "packages.json"
        self.packages.write_text("[]")
        self.record = folder / "resident/prepared.json"
        self.record.parent.mkdir()
        self.write_records([])

    def write_records(self, records):
        place = {
            "source": str(self.original),
            "routine": SWEEP.routine,
            "line": 1,
        }
        self.record.write_text(
            json.dumps(
                {
                    "sources": [{"original": str(self.original)}],
                    "reductions": [{**place, **record} for record in records],
                }
            )
        )

    def append(self, text):
        with self.rewritten.open("a") as source:
            source.write(text)

    def add_entry(self, *parts):
        directory = self.folder / f"entry{len(self.entries)}"
        directory.mkdir()
        spans = []
        plan = []
        for i, (body, mapped) in enumerate(parts):
            first = len(self.rewritten.read_text().splitlines()) + 1
            self.append(body)
            spans.append([first, first + len(body.splitlines()) - 1])
            plan.append(
                f"region {i}: auto schedule fastest-first [{mapped}], locality scores=()"
            )
        (directory / "compiler-report.json").write_text(
            json.dumps({"execution_plan": "\n".join(plan)})
        )
        self.entries.append(
            {
                "directory": str(directory),
                "entry_nests": {
                    "routine": SWEEP.routine,
                    "source": str(self.rewritten),
                    "source_loop_spans": spans,
                },
            }
        )
        self.packages.write_text(json.dumps([{"entries": self.entries}]))


def test_split_without_compiled_reduction(tmp_path, capsys):
    saved = Preparation(tmp_path)
    saved.write_records(
        [
            {"split": ["s"]},
            {
                "variables": ["s"],
                "compiled": False,
                "reason": "its nests were not exported",
            },
        ]
    )
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert "FAIL m::sweep (m.f90:1)" in report
    assert "observed split [s]" in report
    assert "not compiled: its nests were not exported" in report
    assert "missing or ambiguous update plan" in report


def write_plans(folder, *, sequential=False):
    """Two paths over source points, a combine step, then the update."""
    saved = Preparation(folder)
    saved.write_records(
        [{"split": ["s"]}, {"variables": ["s"], "compiled": True}]
    )

    def write_work(limit, stride):
        inner = (
            ""
            if sequential
            else dedent("""\
            fort_red1_v_i = 0 + mod(fort_red1_o, fort_red1_n3) * fort_red1_s3
            fort_red1_o = fort_red1_o / fort_red1_n3
            """)
        )
        return dedent(f"""\
            do fort_red1_slot = 1, fort_red1_{limit}
              do fort_red1_t = fort_red1_slot, fort_red1_total, {stride}
                fort_red1_o = fort_red1_t - 1
                {indent(inner, " " * 16).strip()}
                fort_red1_v_j = fort_red1_l2 + mod(fort_red1_o, fort_red1_n2) * fort_red1_s2
                fort_red1_o = fort_red1_o / fort_red1_n2
                fort_red1_v_k = fort_red1_l1 + fort_red1_o * fort_red1_s1
                {"do fort_red1_v_i = 1, n" if sequential else ""}
                {"end do" if sequential else ""}
              end do
            end do
            """)

    combine = dedent("""\
        do fort_red1_slot = 1, fort_red1_last
          do fort_red1_t = fort_red1_slot, fort_red1_used, 256
            fort_red1_a1 = max(fort_red1_a1, fort_red1_p1(fort_red1_t))
          end do
        end do
        """)
    extra = "" if sequential else " * fort_red1_n3"
    saved.append(
        dedent(f"""\
        fort_red1_wide = int(fort_red1_n1, kind(fort_red1_wide)) * fort_red1_n2{extra}
        fort_red1_total = int(fort_red1_wide)
        fort_red1_last = min(256, fort_red1_total)
        """)
    )
    saved.add_entry((write_work("last", 256), "fort_red1_slot"))
    saved.append("fort_red1_used = min(65536, fort_red1_total)\n")
    saved.add_entry(
        (write_work("used", 65536), "fort_red1_slot"),
        (combine, "fort_red1_slot"),
    )
    saved.append(
        dedent("""\
        else
          do k = 1, n
            ! fort_red1_original
          end do
        end if
        """)
    )
    saved.add_entry((UPDATE, "i,j,k"))
    return saved


def test_partial_results_do_not_prove_point_mapping(tmp_path, capsys):
    write_plans(tmp_path, sequential=True)
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert "reduction mapped [j,k]" in report
    assert "sequential source [i]" in report
    assert "update mapped [i,j,k]" in report


def test_repeated_colours_use_own_region_in_shared_entry(tmp_path, capsys):
    saved = Preparation(tmp_path, UPDATE * 2)
    saved.add_entry((UPDATE, "j,k"), (UPDATE, "i,j,k"))
    first = SWEEP._replace(reduction=None, update=4)
    second = first._replace(line=8, update=11)
    assert not check_expectations(tmp_path, [first, second])
    report = capsys.readouterr().out
    assert "FAIL m::sweep (m.f90:1)" in report
    assert "mapped [j,k], sequential source [i]" in report
    assert "PASS m::sweep (m.f90:8)" in report


def test_missing_update_report_does_not_hide_compiled_reduction(
    tmp_path, capsys
):
    write_plans(tmp_path)
    (tmp_path / "entry2/compiler-report.json").unlink()
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert (
        "observed split [s], compiled [s], reduction mapped [i,j,k]" in report
    )
    assert "missing or ambiguous update plan" in report


def test_inner_loop_cannot_claim_outer_schedule(tmp_path):
    saved = Preparation(tmp_path, UPDATE)
    saved.add_entry((UPDATE, "i,j,k"))
    assert not check_expectations(
        tmp_path, [SWEEP._replace(line=2, update=4, reduction=None)]
    )


def test_missing_records_do_not_turn_split_into_whole_nest(tmp_path):
    saved = write_plans(tmp_path)
    saved.write_records([])
    assert not check_expectations(tmp_path, [SWEEP._replace(reduction=None)])


def test_duplicate_slot_path_cannot_replace_missing_path(tmp_path):
    saved = write_plans(tmp_path)
    first, second, _ = saved.entries
    second["entry_nests"]["source_loop_spans"][0] = first["entry_nests"][
        "source_loop_spans"
    ][0]
    saved.packages.write_text(json.dumps([{"entries": saved.entries}]))
    assert not check_expectations(tmp_path, [SWEEP])


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("fort_red1_total, 65536", "fort_red1_total, 1"),
        ("fort_red1_total, 256", "fort_red1_total, 0"),
        ("min(256, fort_red1_total)", "min(1, fort_red1_total)"),
        ("! fort_red1_original", "! unrelated"),
        (" * fort_red1_n3\n", "\n"),
        ("fort_red1_o / fort_red1_n3", "fort_red1_o / fort_red1_n2"),
        (
            "do fort_red1_slot = 1, fort_red1_used",
            "do fort_red1_slot = 1, fort_red1_last",
        ),
    ],
)
def test_incomplete_reduction_evidence_fails(tmp_path, before, after):
    saved = write_plans(tmp_path)
    assert check_expectations(tmp_path, [SWEEP])
    source = saved.rewritten.read_text()
    assert before in source
    saved.rewritten.write_text(source.replace(before, after, 1))
    assert not check_expectations(tmp_path, [SWEEP])


def test_missing_reduction_records_fail_without_traceback(tmp_path):
    saved = write_plans(tmp_path)
    data = json.loads(saved.record.read_text())
    del data["reductions"]
    saved.record.write_text(json.dumps(data))
    assert not check_expectations(tmp_path, [SWEEP])


def test_conflicting_decline_cannot_satisfy_compiled_reduction(
    tmp_path, capsys
):
    saved = write_plans(tmp_path)
    saved.write_records(
        [
            {"split": ["s"]},
            {"variables": ["s"], "compiled": True},
            {"reason": "declined"},
        ]
    )
    assert not check_expectations(tmp_path, [SWEEP])
    assert "declined" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mapped", "records"),
    [
        ("i,j,k,i", []),
        ("i,j,k", {}),
        (
            "i,j,k",
            [
                {
                    "routine": "m::sweep",
                    "source": "m.f90",
                    "line": 1,
                    "reason": "declined",
                }
            ],
        ),
    ],
)
def test_whole_nest_needs_unambiguous_evidence(tmp_path, mapped, records):
    saved = Preparation(tmp_path, UPDATE)
    saved.add_entry((UPDATE, mapped))
    data = json.loads(saved.record.read_text())
    data["reductions"] = records
    saved.record.write_text(json.dumps(data))
    assert not check_expectations(
        tmp_path, [SWEEP._replace(update=4, reduction=None)]
    )


def test_split_body_cannot_pass_as_whole_without_marker(tmp_path):
    saved = write_plans(tmp_path)
    saved.write_records([])
    text = saved.rewritten.read_text()
    saved.rewritten.write_text(text.replace("! fort_red1_original", ""))
    assert not check_expectations(tmp_path, [SWEEP._replace(reduction=None)])
