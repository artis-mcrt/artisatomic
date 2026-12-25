"""Check the form of the checksum lists in tests/, which the CI jobs give to md5sum."""

import pytest

from artisatomic.base import PYDIR

TESTS_DIR = PYDIR.parent / "tests"
OUTPUT_FILES = ["adata.txt", "compositiondata.txt", "phixsdata_v2.txt", "transitiondata.txt"]
# chargetransfer has one output file, and test_chargetransfer.py checks its list
TEST_NAMES = sorted(path.name for path in TESTS_DIR.iterdir() if path.is_dir() and path.name != "chargetransfer")


def test_the_test_sets_exist():
    """A change of the folder layout must not leave the test below with no set."""
    assert set(TEST_NAMES) >= {"adas", "cmfgen", "cmfgen_lowz", "floers25", "jplt", "kurucz", "mons"}


@pytest.mark.parametrize("testname", TEST_NAMES)
def test_checksum_list_names_the_four_output_files(testname):
    """md5sum checks only the files that a list names, so a list with a missing name hides a file."""
    lines = (TESTS_DIR / testname / "checksums.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split()[1] for line in lines) == OUTPUT_FILES
