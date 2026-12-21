"""Public JSON shared by standalone and resident Entries."""


def assert_gpu_entry_report(report):
    """Verify scoped report schema 3 and its build and execution details."""
    assert report["artifact_schema_version"] == 2
    scoped = report["scoped"]
    assert scoped["schema_version"] == 3
    assert scoped["abi_version"] == 2
    assert scoped["graph_execution"]["abi_version"] == 1
    assert scoped["entry_abi_version"] == 3
    assert {
        "fortran_procedure",
        "cuda_source",
        "fortran_source",
        "numerical_environment",
        "host_threads",
        "definition_changes",
    }.isdisjoint(scoped)

    trace = scoped["runtime_provenance"]
    assert trace["schema_version"] == 2
    records = trace["records"]
    (routine,) = [item for item in records if item["kind"] == "routine"]
    implementations = [r for r in records if r["kind"] == "implementation"]
    assert implementations
    for implementation in implementations:
        assert implementation["routine"] == routine["routine"]
        assert implementation["routine_record_id"] == routine["id"]

    sources = {item["path"]: item for item in report["build_sources"]}
    assert sources["shared_entry.cu"]["role"] == "shared_entry"
    assert sources["shared_interface.f90"]["role"] == "shared_entry"
    contract = scoped["numerical_contract"]
    assert contract["id"] == "separate-arithmetic-v1"
    assert contract == report["numerical_contract"]
    assert contract == sources["shared_entry.cu"]["numerical_contract"]

    assert scoped["argument_order"] == [
        "context",
        "mode",
        *(item["name"] for item in scoped["array_parameters"]),
        *(item["name"] for item in scoped["scalar_parameters"]),
    ]
    assert len(scoped["region_execution"]) == report["parallel_regions"]
    for region in scoped["region_execution"]:
        assert "parallel_loops" not in region
        assert region["gpu_available"] is True
        assert region["reason"] is None
        assert region["sequential_loops"] >= 0
