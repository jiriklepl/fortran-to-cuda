"""Inspect the entries and checked tuples of index array tests."""

import json

from compiler.tests.resident_application_support import prepare_sources


def prepare_source(tmp_path, source, *routines):
    """Prepare one source with the given routines selected."""
    prepared, _ = prepare_sources(tmp_path, {"work.f90": source}, routines)
    return prepared


def read_entries(tmp_path):
    """Read the records of the entries that ``prepare_source`` made."""
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    return package[0]["entries"]


def list_read_checked_tuples(tmp_path):
    """
    List the checked tuples that the nests of the one entry only read.
    """
    (entry,) = read_entries(tmp_path)
    return [
        item
        for item in entry["entry_nests"]["checked_tuples"]
        if item.get("read_only")
    ]


def assert_nest_stays_on_host(prepared, tmp_path):
    """
    Require the nest prepared in ``tmp_path`` to stay on the host, for a
    possible conflict between its iterations.

    A loop inside the nest may be an entry of its own.
    """
    selection = prepared["selection"]
    (refused,) = [*selection["rejected"], *selection.get("descended", ())]
    assert "possible loop-carried conflict" in refused["reason"]
    assert all(
        "alternative_of" in entry["entry_nests"]
        for entry in read_entries(tmp_path)
    )
