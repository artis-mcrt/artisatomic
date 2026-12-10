"""Check the form of the checksum lists in tests/, which the CI jobs give to md5sum."""

import re

import pytest

from artisatomic.base import PYDIR

TESTS_DIR = PYDIR.parent / "tests"
OUTPUT_FILES = ["adata.txt", "compositiondata.txt", "phixsdata_v2.txt", "transitiondata.txt"]
# chargetransfer has one output file, and test_chargetransfer.py checks its list
TEST_NAMES = sorted(path.name for path in TESTS_DIR.iterdir() if path.is_dir() and path.name != "chargetransfer")


def names_in_checksum_list(text: str) -> list[str]:
    """Give the file names of a checksum list. Each line must have the form that md5sum writes."""
    names = []
    for line in text.splitlines():
        match = re.fullmatch(r"[0-9a-f]{32}  (\S+)", line)
        if match is None:
            msg = f"The line {line!r} does not have the form that md5sum writes."
            raise ValueError(msg)
        names.append(match.group(1))
    return names


def test_the_test_sets_exist():
    """A change of the folder layout must not leave the test below with no set."""
    assert set(TEST_NAMES) >= {"adas", "cmfgen", "cmfgen_lowz", "floers25", "jplt", "kurucz", "mons"}


@pytest.mark.parametrize("testname", TEST_NAMES)
def test_checksum_list_names_the_four_output_files(testname):
    """md5sum checks only the files that a list names, so a list with a missing name hides a file."""
    names = names_in_checksum_list((TESTS_DIR / testname / "checksums.txt").read_text(encoding="utf-8"))
    assert sorted(names) == OUTPUT_FILES


def test_names_in_checksum_list_rejects_a_line_of_another_form():
    """md5sum does not check a file whose line has one space between the hash and the name."""
    digest = "0" * 32
    assert names_in_checksum_list(f"{digest}  adata.txt\n") == ["adata.txt"]
    for line in (f"{digest} adata.txt", f"{digest[:31]}  adata.txt", "adata.txt"):
        with pytest.raises(ValueError, match="does not have the form that md5sum writes"):
            names_in_checksum_list(line + "\n")
