"""
Tests for `scripts/select_pre_push_tests.py`.
"""

from pathlib import Path

from scripts.select_pre_push_tests import Selection, main, select_compiler_tests


def write_file(folder: Path, name: str, content: str) -> None:
    """Write UTF-8 text `content` to `folder / name`."""
    (folder / name).write_text(content, encoding="utf-8")


def test_selects_single_changed_module_without_importers(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_one(): pass\n")
    write_file(tmp_path, "test_b.py", "def test_two(): pass\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(
        full_suite=False, targets=("compiler/tests/test_a.py",)
    )


def test_detects_all_import_forms_including_nested(tmp_path: Path):
    write_file(tmp_path, "test_x.py", "def helper(): pass\n")
    write_file(tmp_path, "test_import.py", "import compiler.tests.test_x\n")
    write_file(
        tmp_path,
        "test_import_alias.py",
        "import compiler.tests.test_x as tx\n",
    )
    write_file(
        tmp_path,
        "test_from_pkg.py",
        "from compiler.tests import test_x\n",
    )
    write_file(
        tmp_path,
        "test_from_mod.py",
        "from compiler.tests.test_x import helper\n",
    )
    write_file(tmp_path, "test_rel_pkg.py", "from . import test_x\n")
    write_file(tmp_path, "test_rel_mod.py", "from .test_x import helper\n")
    write_file(
        tmp_path,
        "test_nested.py",
        "def test_it():\n"
        "    if True:\n"
        "        from compiler.tests.test_x import helper\n",
    )
    write_file(tmp_path, "test_unrelated.py", "def test_other(): pass\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_x.py"])

    assert selection == Selection(
        full_suite=False,
        targets=(
            "compiler/tests/test_from_mod.py",
            "compiler/tests/test_from_pkg.py",
            "compiler/tests/test_import.py",
            "compiler/tests/test_import_alias.py",
            "compiler/tests/test_nested.py",
            "compiler/tests/test_rel_mod.py",
            "compiler/tests/test_rel_pkg.py",
            "compiler/tests/test_x.py",
        ),
    )


def test_follows_transitive_chains_and_cycles(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "from compiler.tests import test_c\n")
    write_file(tmp_path, "test_b.py", "from compiler.tests import test_a\n")
    write_file(tmp_path, "test_c.py", "from compiler.tests import test_b\n")
    write_file(tmp_path, "test_d.py", "from . import test_c\n")
    write_file(tmp_path, "test_other.py", "def test_other(): pass\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(
        full_suite=False,
        targets=(
            "compiler/tests/test_a.py",
            "compiler/tests/test_b.py",
            "compiler/tests/test_c.py",
            "compiler/tests/test_d.py",
        ),
    )


def test_omits_deleted_module_but_selects_importer(tmp_path: Path):
    write_file(
        tmp_path,
        "test_importer.py",
        "from compiler.tests import test_deleted\n",
    )

    selection = select_compiler_tests(
        tmp_path, ["compiler/tests/test_deleted.py"]
    )

    assert selection == Selection(
        full_suite=False, targets=("compiler/tests/test_importer.py",)
    )


def test_returns_empty_for_pure_deletion_without_importers(tmp_path: Path):
    write_file(tmp_path, "test_other.py", "def test_other(): pass\n")

    selection = select_compiler_tests(
        tmp_path, ["compiler/tests/test_deleted.py"]
    )

    assert selection == Selection(full_suite=False, targets=())


def test_ignores_dynamic_imports(tmp_path: Path):
    write_file(
        tmp_path,
        "test_a.py",
        "import importlib\n"
        "def test_dyn():\n"
        "    importlib.import_module('compiler.tests.test_b')\n"
        "    __import__('compiler.tests.test_b')\n",
    )
    write_file(tmp_path, "test_b.py", "def test_b(): pass\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_b.py"])

    assert selection == Selection(
        full_suite=False, targets=("compiler/tests/test_b.py",)
    )


def test_skips_subdirectory_py_files(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    write_file(fixtures, "bad.py", "def broken(:\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(
        full_suite=False, targets=("compiler/tests/test_a.py",)
    )


def test_syntax_error_falls_back_to_full_suite(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    write_file(tmp_path, "test_broken.py", "def broken(:\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_invalid_utf8_falls_back_to_full_suite(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    (tmp_path / "test_bad_bytes.py").write_bytes(b"\xff\xfe\x00")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_broken_symlink_falls_back_to_full_suite(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    (tmp_path / "test_dangling.py").symlink_to(tmp_path / "missing.py")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_star_import_from_package_falls_back_to_full_suite(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    write_file(tmp_path, "test_star.py", "from compiler.tests import *\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_relative_star_import_falls_back_to_full_suite(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    write_file(tmp_path, "test_star.py", "from . import *\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_star_import_from_known_module_narrows(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def helper(): pass\n")
    write_file(tmp_path, "test_abs.py", "from compiler.tests.test_a import *\n")
    write_file(tmp_path, "test_rel.py", "from .test_a import *\n")
    write_file(tmp_path, "test_other.py", "def test_other(): pass\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(
        full_suite=False,
        targets=(
            "compiler/tests/test_a.py",
            "compiler/tests/test_abs.py",
            "compiler/tests/test_rel.py",
        ),
    )


def test_non_test_module_importing_changed_test_falls_back(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def helper(): pass\n")
    write_file(tmp_path, "conftest.py", "from compiler.tests import test_a\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_non_test_module_transitive_import_falls_back(tmp_path: Path):
    write_file(tmp_path, "test_a.py", "def helper(): pass\n")
    write_file(tmp_path, "test_b.py", "from compiler.tests import test_a\n")
    write_file(tmp_path, "ir_support.py", "from . import test_b\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(full_suite=True, targets=())


def test_test_importing_non_test_module_still_narrows(tmp_path: Path):
    write_file(tmp_path, "ir_support.py", "VALUE = 1\n")
    write_file(tmp_path, "test_a.py", "from compiler.tests import ir_support\n")
    write_file(tmp_path, "test_b.py", "from compiler.tests import ir_support\n")

    selection = select_compiler_tests(tmp_path, ["compiler/tests/test_a.py"])

    assert selection == Selection(
        full_suite=False, targets=("compiler/tests/test_a.py",)
    )


def test_cli_prints_sorted_targets_and_exits_zero(tmp_path: Path, capsys):
    write_file(tmp_path, "test_a.py", "def helper(): pass\n")
    write_file(tmp_path, "test_z.py", "from compiler.tests import test_a\n")
    write_file(tmp_path, "test_m.py", "from compiler.tests import test_a\n")

    code = main([str(tmp_path), "compiler/tests/test_a.py"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == (
        "compiler/tests/test_a.py\n"
        "compiler/tests/test_m.py\n"
        "compiler/tests/test_z.py\n"
    )


def test_cli_pure_deletion_prints_nothing_and_exits_zero(
    tmp_path: Path, capsys
):
    write_file(tmp_path, "test_other.py", "def test_other(): pass\n")

    code = main([str(tmp_path), "compiler/tests/test_deleted.py"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == ""


def test_cli_fallback_prints_nothing_and_exits_two(tmp_path: Path, capsys):
    write_file(tmp_path, "test_a.py", "def test_a(): pass\n")
    write_file(tmp_path, "test_broken.py", "def broken(:\n")

    code = main([str(tmp_path), "compiler/tests/test_a.py"])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
