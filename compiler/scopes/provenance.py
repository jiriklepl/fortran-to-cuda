"""
Small compiler-owned identities for optional actual submission diagnostics.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

_SCHEMA_VERSION = 2


class Provenance:
    """
    The trace records of an entry, by their ids.

    A record says what a generated function is: an entry, or the
    implementation of one of its regions. The runtime reports a record by
    its id.
    """

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, kind: str, **facts: Any) -> str:
        """
        Add a record of ``kind`` with ``facts`` and return its id.

        The id is the SHA-256 of the record, so the same facts get the same
        id.
        """
        record = {"kind": kind, **facts}
        identity = sha256(
            json.dumps(
                {"schema_version": _SCHEMA_VERSION, **record},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self.records[identity] = {"id": identity, **record}
        return identity

    def make_report(self) -> dict[str, Any]:
        """Make the part of an entry's report that holds the records."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "available": True,
            "activation": "FORT_RUNTIME_TRACE=1",
            "runtime_api": [
                "fort_scope_trace_set_v1",
                "fort_scope_trace_restore_v1",
            ],
            "records": [self.records[key] for key in sorted(self.records)],
            "unknown": "unknown",
            "semantics": "actual API submission and completed coherence commits; no physical execution timestamps",
            "batch_worker_attribution": "unavailable unless the individual implementation is explicitly tagged",
            "execution_error_attribution": "unavailable; existing numerical error reporting is unchanged",
        }
