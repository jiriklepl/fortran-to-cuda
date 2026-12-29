"""Show failures as tests run and summarize results for pre-push."""

import os
from collections import Counter
from pathlib import Path
from typing import Literal, NamedTuple

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_report_teststatus(report: pytest.TestReport | pytest.CollectReport):
    """Replace the progress letter for a failure with its test and phase."""
    status = yield
    if not report.failed:
        return status

    category, _, word = status
    label = word if isinstance(word, str) else word[0]
    phase = "" if report.when == "call" else f" ({report.when})"
    return category, f"\n{label} {report.nodeid}{phase}\n", word


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item):
    """Send actual marker membership with the worker's report."""
    # Keywords include node names, and user properties belong to the test.
    report = yield
    report.ftc_cuda = item.get_closest_marker("cuda") is not None
    return report


def pytest_configure(config: pytest.Config) -> None:
    """Collect counts only on the pre-push controller."""
    if os.environ.get("FTC_PRE_PUSH_REPORT") and not hasattr(
        config, "workerinput"
    ):
        config.pluginmanager.register(Report())


class Result(NamedTuple):
    outcome: Literal["passed", "failed", "errored", "skipped"]
    cuda: bool
    reason: str


def get_skip_reason(report: pytest.TestReport) -> str:
    """Keep each reason on one line."""
    detail = report.longrepr
    if isinstance(detail, (tuple, list)):
        reason = detail[2].removeprefix("Skipped: ")
    else:
        reason = getattr(report, "wasxfail", "unknown reason")
    return " ".join(reason.split())


def format_counts(label: str, results: list[Result]) -> str:
    """Count each outcome for one row of the report."""
    counts = Counter(result.outcome for result in results)
    return (
        f"pre-push: {label}: {counts['passed']} passed, "
        f"{counts['failed']} failed, {counts['errored']} errored, "
        f"{counts['skipped']} skipped"
    )


def format_skips(tests: list[Result], subtests: list[Result]) -> list[str]:
    """Print each reason once, with separate test and subtest counts."""
    groups: dict[str, list[str]] = {}
    for label, results in (("skips", tests), ("subtest skips", subtests)):
        skips = [result for result in results if result.outcome == "skipped"]
        counts = Counter(skip.reason for skip in skips)
        cuda = Counter(skip.reason for skip in skips if skip.cuda)

        for reason, count in counts.items():
            group = f"{label}: {count} ({cuda[reason]} CUDA)"
            groups.setdefault(reason, []).append(group)

    return [
        f"pre-push: {', '.join(entries)} {reason}"
        for reason, entries in sorted(groups.items())
    ]


class Report:
    """Combine the phases of each test before counting outcomes."""

    def __init__(self) -> None:
        self.tests: dict[str, Result] = {}
        self.subtests: list[Result] = []

        self.incomplete = False

    def pytest_testnodedown(self, error: object | None) -> None:
        """A replacement worker cannot recover the crashed test's result."""
        if error is not None:
            self.incomplete = True

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """A collection failure leaves the selected set unknown."""
        if report.failed:
            self.incomplete = True

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record one phase from a worker."""
        if report.when != "call" and report.passed:
            return

        cuda = getattr(report, "ftc_cuda", False)
        outcome = report.outcome
        if report.failed and report.when != "call":
            outcome = "errored"

        reason = get_skip_reason(report) if report.skipped else ""
        result = Result(outcome, cuda, reason)
        if isinstance(report, pytest.SubtestReport):
            self.subtests.append(result)
            return

        previous = self.tests.get(report.nodeid)
        if (
            previous
            and previous.outcome in ("failed", "errored")
            and report.skipped
        ):
            return

        self.tests[report.nodeid] = result

    def pytest_sessionfinish(
        self, session: pytest.Session, exitstatus: int
    ) -> None:
        """Leave the hook a report to print after pytest exits."""
        if self.incomplete or len(self.tests) != session.testscollected:
            return

        if exitstatus not in (
            pytest.ExitCode.OK,
            pytest.ExitCode.TESTS_FAILED,
            pytest.ExitCode.NO_TESTS_COLLECTED,
        ):
            return

        tests = list(self.tests.values())
        cuda = [test for test in tests if test.cuda]
        lines = [format_counts("selected", tests), format_counts("cuda", cuda)]

        if not cuda:
            lines[-1] += " (no CUDA tests selected)"
        elif all(test.outcome == "skipped" for test in cuda):
            lines[-1] += f" (all {len(cuda)} CUDA tests skipped)"

        if self.subtests:
            lines.append(format_counts("subtests", self.subtests))
        lines.extend(format_skips(tests, self.subtests))

        path = Path(os.environ["FTC_PRE_PUSH_REPORT"])
        try:
            temporary = path.with_suffix(".tmp")
            temporary.write_text("\n".join(lines))
            temporary.replace(path)
        except (OSError, UnicodeError):
            # The hook reports missing counts without changing pytest's status.
            pass
