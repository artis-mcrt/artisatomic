#!/usr/bin/env python3
"""Read levels, transitions and collision strengths from files in the ADAS adf04 format.

Authors at QUB (Queen's University Belfast) made the Co, Sr I and Fe files. The Ca III file comes
from OPEN-ADAS (https://open.adas.ac.uk). The reader had the name readqubdata before, and the
handlers had the names "qub" and "qub_cobalt" (see ionhandlers.renamed_handlers).

The Sr I file comes from Dougan, D. J., McElroy, N. E., Ballance, C. P., Ramsbottom, C. A. (2025),
MNRAS, 541, 367-383, doi:10.1093/mnras/staf1013. The Co data in co_tyndall comes from a private
communication (see atomic-data-adas/README.txt).
"""

import re
import string
import typing as t
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

# the "cmfgen_qubphixs" handler takes the CMFGEN phot files for an ion with no QUB cross sections.
# readhillierdata imports nothing from this module, so the import is not circular.
from artisatomic import readhillierdata
from artisatomic.base import add_handlers_if_not_set
from artisatomic.base import check_no_nulls
from artisatomic.base import compression_extensions
from artisatomic.base import count_text
from artisatomic.base import empty_transitions_schema
from artisatomic.base import find_file_check_extension
from artisatomic.base import fixed_width_column
from artisatomic.base import get_nist_ionization_energies_ev
from artisatomic.base import hc_in_ev_cm
from artisatomic.base import ion_filename_pattern
from artisatomic.base import ion_label
from artisatomic.base import ions_from_filenames
from artisatomic.base import log_and_print
from artisatomic.base import log_comment
from artisatomic.base import log_detail
from artisatomic.base import log_source
from artisatomic.base import nist_ionization_energy_ev
from artisatomic.base import path_in_data_folder
from artisatomic.base import PhixsChannels
from artisatomic.base import PhixsData
from artisatomic.base import PYDIR
from artisatomic.base import ryd_to_ev
from artisatomic.base import TESTMODE
from artisatomic.base import upsilon_schema
from artisatomic.base import xopen_check_extension
from artisatomic.levelnames import convert_eissner_to_standard
from artisatomic.levelnames import eissner_shell_orders
from artisatomic.levelnames import eissner_total_l_is_possible
from artisatomic.levelnames import expand_standard_config
from artisatomic.levelnames import get_config_parity
from artisatomic.levelnames import is_eissner_config
from artisatomic.levelnames import lchars
from artisatomic.levelnames import lchars_lower
from artisatomic.levelnames import looks_like_eissner_config
from artisatomic.levelnames import split_count_and_n
from artisatomic.phixs import reduce_phixs_tables

adasfolder = PYDIR / ".." / "atomic-data-adas"
adaspath = adasfolder.resolve()


def _move_into(source: Path, target: Path) -> list[Path]:
    """Move source to target, and merge two directories. Return each path that stays at the source."""
    if not target.exists() and not target.is_symlink():
        source.rename(target)
        return []
    if source.is_dir() and not source.is_symlink() and target.is_dir():
        staying = [path for entry in sorted(source.iterdir()) for path in _move_into(entry, target / entry.name)]
        if not staying:
            source.rmdir()
        return staying
    if source.name == ".DS_Store":
        # the Finder writes this file into each directory, so the target always has one
        source.unlink()
        return []
    return [source]


def _move_old_data_directory(oldpath: Path, newpath: Path) -> None:
    if oldpath.is_symlink():
        if newpath.exists() or newpath.is_symlink():
            print(f"WARNING: {oldpath} is a symbolic link. Move its files to {newpath}, then remove the link.")
        else:
            oldpath.rename(newpath)
            print(f"Renamed the symbolic link {oldpath} to {newpath}")
        return
    if not oldpath.is_dir():
        return
    staying = _move_into(oldpath, newpath)
    print(f"Moved the files of {oldpath} to {newpath}")
    if staying:
        names = ", ".join(str(path.relative_to(oldpath)) if path != oldpath else "." for path in staying[:5])
        more = f" and {len(staying) - 5} more" if len(staying) > 5 else ""
        print(f"WARNING: {oldpath} keeps these files, because {newpath} has files with the same names: {names}{more}")


def rename_old_data_directory(oldpath: Path, newpath: Path) -> None:
    """Rename the data directory from its old name, atomic-data-qub, to the new name.

    After an update of the repository, the new directory holds the tracked files, and the old
    directory holds the files that Git does not track. The function then moves each of those
    files. It does not replace a file of the new directory, and it gives a warning for each file
    that stays. The data of a symbolic link is in a different place, so the function renames the
    link and does not move that data. A failure gives a warning, because the conversion can
    continue without the old directory.
    """
    try:
        _move_old_data_directory(oldpath, newpath)
    except OSError as error:
        print(f"WARNING: could not move the files of {oldpath} to {newpath}: {error}")


# not resolved: a symbolic link must stay a link, so that the function above can find it
old_adaspath = (PYDIR / "..").resolve() / "atomic-data-qub"


def rename_old_adas_directory() -> None:
    """Rename the old data directory of this reader. The two paths come from the module at this time, so a test can set them."""
    rename_old_data_directory(old_adaspath, adaspath)


# not resolved below the data folder: a link there must not put its target into a comment line
tyndall_co3_path = adaspath / ("co_tyndall_test_sample" if TESTMODE else "co_tyndall")

# the "source:" line of the comment blocks in the output files (see Handler.description in iondata.py)
description = (
    "files in the ADAS adf04 format, in the folder atomic-data-adas of the artisatomic repository (see its README.txt)"
)
description_co4 = (
    "the ground level of Co IV (3d6 5D4) as a constant in the code of artisatomic, with no transition, and the"
    " ionisation energy of the NIST Atomic Spectra Database, https://physics.nist.gov/asd, doi:10.18434/T4W30F"
)


def description_of_ion(atomic_number: int, ion_stage: int) -> str:
    """Give the "source:" line of an ion. No file gives the one level of Co IV."""
    return description_co4 if (atomic_number, ion_stage) == (27, 4) else description


# The origin of the files of one element or one ion. atomic-data-adas/README.txt holds the same
# facts, so change the two together. Co IV has no entry, because no file gives its one level.
qub_origin = "Authors at Queen's University Belfast (QUB) made the {} files."
ion_origins: dict[tuple[int, int | None], str] = {
    (27, 3): qub_origin.format("Co III") + " They come from a private communication.",
    (26, None): qub_origin.format("Fe"),
    (38, 1): (
        "Authors at Queen's University Belfast (QUB) made the Sr I file: Dougan, D. J., McElroy, N. E.,"
        " Ballance, C. P., Ramsbottom, C. A. (2025), MNRAS, 541, 367-383, doi:10.1093/mnras/staf1013"
    ),
    (
        20,
        3,
    ): "The Ca III file comes from OPEN-ADAS, https://open.adas.ac.uk (atomic-data-adas/20_3.txt gives its address).",
}
qub_cobalt_phixs_description = "the Co cross sections of Queen's University Belfast (private communication)"

# the name of a data file, e.g. 26_2.adf04 or 26_2.adf04.zst
adas_filename_pattern = ion_filename_pattern(".adf04")


class ADASEnergyLevel(t.NamedTuple):
    """One energy level of an ADAS calculation."""

    levelname: str
    adas_id: int
    twosplusone: int
    l: int
    j: float | None  # None for a level that is an LS term
    energyabovegsinpercm: float
    g: float
    parity: int | None  # None where the configuration determines no parity
    # L and 2S + 1 of a level that is an LS term (the file has no J), for the rules of add_level_ids_forbidden()
    lsterm_l: int | None = None
    lsterm_twosplusone: int | None = None


# The ions whose adf04 file the built-in selection does not take. An ion handlers JSON file can still
# name the adas handler for them. The OPEN-ADAS Ca III file 20_3.adf04 is the test file of the
# Eissner notation (tests/adas). It has 86 LS terms, 65 of them above the ionisation energy, and no
# cross sections. CMFGEN Ca III has 232 J levels and its own cross sections.
ions_not_offered = frozenset({(20, 3)})


def extend_ion_list(
    ion_handlers,
):
    """Add every ion with an ADAS adf04 file to ion_handlers under the "adas" handler."""
    # the files ship compressed or plain, so match every form of the name that a reader accepts
    adasfiles = [f for ext in compression_extensions for f in adaspath.glob(f"*_*.adf04{ext}")]
    # each name holds the atomic number and the ion stage, e.g. 26_2.adf04
    adasions = [ion for ion in ions_from_filenames(adasfiles, adas_filename_pattern) if ion not in ions_not_offered]

    return add_handlers_if_not_set(
        ion_handlers,
        adasions,
        "adas",
    )


adf04_section_end = "-1"


def without_unclosed_parent_term(config: str) -> str:
    """Remove a parent term at the end of a configuration that has no closing parenthesis.

    The configuration column of an adf04 file has 18 characters, so a long configuration can end in
    the middle of a parent term: '3s23p63d5(4P)4s(3P'. The letter of that term is not an orbital.
    """
    if config.count("(") > config.count(")"):
        return config[: config.rfind("(")]
    return config


def adf04_first_field(line: str) -> str:
    """Return the first whitespace-separated field of the line, or "" when it holds none."""
    fields = line.split(maxsplit=1)
    return fields[0] if fields else ""


def is_adf04_terminator(line: str) -> bool:
    """Report whether the line is the row that ends an adf04 section.

    The level block and the collision block each end with such a row. Writers pad it
    differently, so the test is on the first field and not on a fixed column. The loop over the
    collision rows makes the same test on the first field, which it needs for a second test.
    """
    return adf04_first_field(line) == adf04_section_end


# These values give the fixed columns of the specification. A collision row is a1,i3,i4,16e8.2.
# The process code and the two file indices fill the first 8 columns, and each value has 8
# columns. The line with the temperatures is f5.1,i5,6x,14e8.2: ZEFF (the effective charge), ITYP
# (the type of the collision data), and the temperatures from column 17.
adf04_index_width = 4
adf04_value_width = 8
adf04_ityp_columns = slice(5, 10)
adf04_temperature_offset = 16
# the columns a1,i3 of a collision row hold an upper file index of 999 at most
adf04_largest_i3 = 10 ** (adf04_index_width - 1) - 1
# Some files have a second layout of the collision rows, 2i5,16e8.2. Each file index has 5 columns,
# the row has no process code, and the values start 2 columns later. The line with the
# temperatures of such a file is in the fixed columns of the specification.
adf04_wide_index_width = 5

# adf04 writes the exponent with no "E": 1.23-04 means 1.23e-04. The "E" goes only after a digit
# or a point. A leading sign and a number that already has an "E" stay as they are.
adf04_exponent_pattern = r"([0-9.])([-+])"

# A complete value of a collision row has a mantissa and an exponent of two or three digits with
# its sign. A cut at a wrong column gives a part of a value, for example "6.27E+0" or "8", which
# is also a number. Fortran writes asterisks if a value does not fit its columns.
adf04_complete_value_pattern = r"^(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)[Ee]?[-+][0-9]{2,3}|\*+)$"


def adf04_float(offset: int, length: int) -> pl.Expr:
    """Return an expression for the fixed columns as a float. A blank or unreadable field gives a null."""
    return (
        fixed_width_column(offset, length)
        .str.replace_all(adf04_exponent_pattern, "${1}E${2}")
        .cast(pl.Float64, strict=False)
    )


def adf04_number(text: str) -> float:
    """Convert a number in the ADAS form, where the exponent has a sign and no letter ("5.00+03")."""
    return float(re.sub(adf04_exponent_pattern, r"\1E\2", text))


def adf04_file_index(offset: int, length: int, prefix: str = "") -> pl.Expr:
    """Return an expression for a file index in the fixed columns. Other text gives a null.

    Fortran writes an integer at the right of its columns, with no sign and no zero at the left.
    A different text, for example "005" or "12 ", shows that the columns hold something else.
    The prefix is a pattern for the characters that come before the integer.
    """
    pattern = rf"^{prefix} *([1-9][0-9]*)$"
    return pl.col("line").str.slice(offset, length).str.extract(pattern, 1).cast(pl.Int64, strict=False)


def adf04_upper_file_index(levelcount: int) -> pl.Expr:
    """Return an expression for the upper file index of a collision row.

    Columns 1 to 4 hold the process code (a blank, "1", "2" or "3") and the file index. These
    columns cannot hold a file index above 999. A file with more levels thus has no column for the
    process code, and columns 1 to 4 are the file index. A text such as "1 23" is a process code
    and a file index in each file.
    """
    index_after_code = adf04_file_index(0, adf04_index_width, prefix="[ 123]")
    if levelcount <= adf04_largest_i3:
        return index_after_code
    return pl.coalesce(adf04_file_index(0, adf04_index_width), index_after_code)


def adf04_file_index_columns(index_width: int, levelcount: int) -> tuple[pl.Expr, pl.Expr]:
    """Return the expressions for the upper and the lower file index of a collision row.

    index_width is the number of columns of each file index. Only a row in the fixed columns of
    the specification has a process code.
    """
    lower = adf04_file_index(index_width, index_width)
    if index_width == adf04_index_width:
        return adf04_upper_file_index(levelcount), lower
    return adf04_file_index(0, index_width), lower


def adf04_rows_in_each_layout(collision_lines: list[str], levelcount: int) -> tuple[int, int]:
    """Return the count of collision rows in the layout of the specification, and the count in the 5-column layout.

    A row is in a layout if the columns of that layout give two file indices and a complete A-value.
    A file index must end at the last of its columns. The test of the A-value keeps out a row whose
    values are in other columns. The reader does not check the other values of a row.

    The layout is a property of the file, as the notation of the configurations is. A decision for
    each row could read a row of one layout in the columns of the other layout.
    """

    def in_layout(index_width: int) -> pl.Expr:
        upper, lower = adf04_file_index_columns(index_width, levelcount)
        avalue = fixed_width_column(2 * index_width, adf04_value_width)
        return upper.is_not_null() & lower.is_not_null() & avalue.str.contains(adf04_complete_value_pattern)

    specification_rows, wide_rows = (
        pl.LazyFrame({"line": collision_lines}, schema={"line": pl.String})
        .select(
            specification=in_layout(adf04_index_width).sum(),
            wide=in_layout(adf04_wide_index_width).sum(),
        )
        .collect()
        .row(0)
    )
    return specification_rows, wide_rows


# The specification writes each value with a decimal point. Some files omit it. The lookahead
# stops a match in the middle of a number, so "4.10+05" does not give 4.10.
decimal_number_pattern = r"\d+(?:\.\d*)?(?![0-9.,+\-EeDd])"

# The groups are: IZ (the ion charge), IZ0 (the atomic number), IZ1 (the ion stage) and the
# ionisation potential. The specification lets a file omit the parent term after the ionisation
# potential. Some files also leave the element symbol blank.
adf04_header_regex = re.compile(rf"\s*[A-Za-z]{{0,2}}\s*\+\s*(\d+)\s+(\d+)\s+(\d+)\s+({decimal_number_pattern})")

# The groups are: the file index, the configuration, the multiplicity (2S+1), L as a hexadecimal
# digit, J, and the energy above the ground level. The configuration column has no fixed width
# or format, so ".*?" captures it. It is not greedy, because the text after the energy can have
# a second group of the form "(n)L(J)".
adf04_level_regex = re.compile(
    rf"\s*(\d+)\s+(.*?)\s+\((\d+)\)([0-9A-Fa-f])\(\s*({decimal_number_pattern})\)\s+({decimal_number_pattern})"
)


def _read_adf04_header(line: str, atomic_number: int, ion_stage: int, filepath: str | Path) -> float:
    """Return the ionisation energy in eV from the adf04 header. The header must name the requested ion."""
    headermatch = adf04_header_regex.match(line)
    if headermatch is None:
        msg = f"Cannot read the adf04 header line in {filepath}: {line.rstrip()!r}"
        raise ValueError(msg)
    header_ion_charge = int(headermatch[1])
    header_atomic_number = int(headermatch[2])
    header_ion_stage = int(headermatch[3])
    ionization_energy_percm = float(headermatch[4])

    if atomic_number != header_atomic_number:
        msg = f"Atomic number ({atomic_number}) does not match that read from {filepath} ({header_atomic_number})"
        raise ValueError(msg)
    if ion_stage != header_ion_stage:
        msg = f"Ion stage ({ion_stage}) does not match that read from {filepath} ({header_ion_stage})"
        raise ValueError(msg)
    if header_ion_charge + 1 != header_ion_stage:
        msg = (
            f"The header of {filepath} gives the ion charge {header_ion_charge} and the ion stage"
            f" {header_ion_stage}. The ion stage must be the ion charge plus 1."
        )
        raise ValueError(msg)

    return ionization_energy_percm * hc_in_ev_cm


def _read_adf04_temperatures(line: str, filepath: str | Path) -> list[float]:
    """Return the temperatures of the line that holds ZEFF, ITYP and the temperatures.

    The fields must be in the fixed columns of the specification. Each layout of the collision
    rows that the reader accepts has this line in those columns. A file with this line in other
    columns stops here with an error. Without this check, such a file can give rows with no value
    or with a wrong value.
    """
    line = line.rstrip()
    if not line:
        msg = f"{filepath} ends before the line that gives the temperatures of the collision strengths"
        raise ValueError(msg)
    # ITYP=3 gives an upsilon value for each electron temperature. ITYP=1 gives a collision
    # strength for each value of a threshold parameter, and this reader cannot use them.
    ityp_text = line[adf04_ityp_columns].strip()
    if not ityp_text.isascii() or not ityp_text.isdigit() or int(ityp_text) != 3:
        msg = (
            f"{filepath} does not give an upsilon value for each electron temperature."
            f" The adf04 ITYP field must be 3, and it is {ityp_text!r}"
        )
        raise ValueError(msg)

    temperatures = [
        line[start : start + adf04_value_width].strip()
        for start in range(adf04_temperature_offset, len(line), adf04_value_width)
    ]
    # not an assert: input validation must survive python -O
    if not temperatures:
        msg = f"{filepath} names no temperatures for its collision strengths"
        raise ValueError(msg)
    if temperatures != line[adf04_temperature_offset:].split():
        msg = (
            f"{filepath} does not give the temperatures in the fixed columns of the adf04 specification"
            f" (f5.1,i5,6x,14e8.2): {line!r}"
        )
        raise ValueError(msg)
    try:
        return [adf04_number(text) for text in temperatures]
    except ValueError:
        msg = f"{filepath} has a temperature that is not a number: {line!r}"
        raise ValueError(msg) from None


def _eissner_order_of_file(levels: list[tuple[str, int]], filepath: str | Path, flog) -> str | None:
    """Return the order of the Eissner shell characters of a file, or None for a file in standard notation.

    Each level is its configuration and its total L. The notation is a property of the file. A
    label such as "21" in a file with standard notation is also a valid Eissner configuration.
    A decision for each level therefore gives wrong level names.
    """
    configs = [config for config, _total_l in levels]
    # A blank field has no notation, so it does not count.
    if 2 * sum(looks_like_eissner_config(config) for config in configs) <= sum(bool(config) for config in configs):
        return None

    # The total L of a level shows the order. The count of all levels decides, because one level
    # with a wrong L in the file must not stop the run.
    agreement = {
        order: sum(
            is_eissner_config(config, order) and eissner_total_l_is_possible(config, total_l, order)
            for config, total_l in levels
        )
        for order in eissner_shell_orders
    }
    order = max(agreement, key=lambda name: agreement[name])
    counts = ", ".join(
        f"{count} of {len(levels)} levels agree with the {name} order" for name, count in agreement.items()
    )
    log_comment(flog, ("adata",), f"The reader found Eissner notation in the electron configurations ({counts})")

    # The digits of a defective Eissner configuration must not become the name of a level. A
    # blank field or a label is not an Eissner configuration, and the reader keeps its text.
    for config in configs:
        if looks_like_eissner_config(config) and not is_eissner_config(config, order):
            msg = f"{filepath} uses Eissner notation, but the reader cannot read the configuration {config!r}"
            raise ValueError(msg)
    labels = [config for config in configs if not looks_like_eissner_config(config)]
    if labels:
        log_comment(
            flog, ("adata",), f"WARNING: {len(labels)} levels have no Eissner configuration, for example {labels[0]!r}."
        )
    if agreement[order] < len(levels) - len(labels):
        log_comment(
            flog,
            ("adata",),
            f"WARNING: The shells of {len(levels) - len(labels) - agreement[order]} levels cannot give their total L."
            " The file possibly uses a different order of the Eissner shell characters.",
        )
    return order


def _split_at_terms(config: str) -> Iterator[tuple[str, bool]]:
    """Yield each part of a configuration, and True if the part is a term in parentheses.

    The column of the configuration has 18 characters, so a term can have no closing parenthesis.
    """
    depth = 0
    start = 0
    for position, char in enumerate(config):
        if char == "(":
            if depth == 0:
                yield config[start:position], False
                start = position
            depth += 1
        elif char == ")" and depth > 0:
            depth -= 1
            if depth == 0:
                yield config[start : position + 1], True
                start = position + 1
    yield config[start:], depth > 0


def _standardise_config(config: str, *, eissner_order: str | None) -> str:
    """Return the configuration in standard notation. eissner_order is None for a file in standard notation."""
    config = config.strip()
    if eissner_order is not None and is_eissner_config(config, eissner_order):
        return convert_eissner_to_standard(config, eissner_order)

    # Each term in parentheses stays in upper case, e.g. "3D6(5D)4DA" becomes "3d6(5D)4d10".
    return "".join(
        part if is_term else expand_standard_config(part.lower()) for part, is_term in _split_at_terms(config)
    )


def read_adf04(
    filepath: str | Path,
    flog,
    electrontemperature: float,
    atomic_number: int,
    ion_stage: int,
    *,
    contents: str = "The levels, the transitions and the collision strengths",
    origin: str | None = None,
) -> tuple[float, list[ADASEnergyLevel], pl.DataFrame, pl.DataFrame]:
    """Read levels and effective collision strengths from an ADAS adf04 file.

    The collision strengths come from the tabulated temperature nearest to electrontemperature,
    as readhillierdata.read_coldata() picks them for the CMFGEN files.

    The comment blocks name the file as the source of contents. origin is the sentence of
    ion_origins for the file, which follows the file name in the blocks.

    Returns four values:
    - the ionisation energy in eV;
    - the levels;
    - a frame of upsilon values (see base.upsilon_schema), with one row for each pair of level ids;
    - the parsed collision rows.

    The caller takes the A-values from the collision rows, which saves a second read and a second
    parse of the file. The file numbers levels from one, and the rest of the code looks up id n at
    list index n - 1. The reader therefore checks that the file indices are contiguous and 1-based.
    """
    energylevels: list[ADASEnergyLevel] = []
    log_comment(flog, ("adata", "transitiondata"), f"{contents} come from {path_in_data_folder(filepath, adasfolder)}.")
    if origin is not None:
        log_comment(flog, ("adata", "transitiondata"), origin)
    with xopen_check_extension(filepath) as fleveltrans:
        line = fleveltrans.readline()
        ionization_energy_ev = _read_adf04_header(line, atomic_number, ion_stage, filepath)
        log_and_print(flog, f"The file gives an ionisation energy of {ionization_energy_ev:.7f} eV.")
        # A note between two 'C-' rule lines can sit inside the level block, and the reader skips
        # its lines. The loops stop at the '-1' rows, so the reader never reads a note after the
        # collision block.
        atomic_group_note = False
        levelrows: list[tuple[str, ...]] = []
        while True:
            line = fleveltrans.readline()
            if not line or is_adf04_terminator(line):
                break
            if line.startswith("C-"):
                atomic_group_note = not atomic_group_note
                continue
            if atomic_group_note:
                continue

            levelmatch = adf04_level_regex.match(line)
            if levelmatch is None:
                msg = f"Cannot read the adf04 level line in {filepath}: {line.rstrip()!r}"
                raise ValueError(msg)
            levelrows.append(levelmatch.groups())

        eissner_order = _eissner_order_of_file(
            [(config, int(l_hex, 16)) for _index, config, _multiplicity, l_hex, _j, _energy in levelrows],
            filepath,
            flog,
        )

        # In an LS-resolved file, each level is a term, and XJ is (statistical weight - 1) / 2 of the
        # term. That value is more than S + L, the largest J, for each term with S > 0 and L > 0. For
        # a term with S = 0 or L = 0 it is the only J, so such a term alone cannot show the coupling.
        ls_resolved = all(
            float(j) == (int(multiplicity) * (2 * int(l_hex, 16) + 1) - 1) / 2
            for _index, _config, multiplicity, l_hex, j, _energy in levelrows
        ) and any(
            int(multiplicity) > 1 and int(l_hex, 16) > 0
            for _index, _config, multiplicity, l_hex, _j, _energy in levelrows
        )
        if ls_resolved:
            log_comment(
                flog,
                ("adata",),
                "Each level of the file is an LS term, so the XJ field gives the statistical weight of the term and"
                " not a J value. The levels have no J value. The rules of LS coupling apply in place of the delta J rule.",
            )

        for adas_id, fileconfig, multiplicity, l_hex, j, energy_percm in levelrows:
            config = _standardise_config(fileconfig, eissner_order=eissner_order)
            xj = float(j)
            # a null J turns off the delta J rule of add_level_ids_forbidden() for the level
            energylevel = ADASEnergyLevel(
                config,
                int(adas_id),
                int(multiplicity),
                int(l_hex, 16),
                None if ls_resolved else xj,
                float(energy_percm),
                2 * xj + 1,
                0,
                int(l_hex, 16) if ls_resolved else None,
                int(multiplicity) if ls_resolved else None,
            )

            # hasterm=False: an adf04 name is all configuration, because the file keeps 2S+1 and
            # L in their own columns (read just above). A cut of a term off the end would lose
            # the last orbital of '3S2 3P6 3D5 4P1'. It would also read the bare '5s2' as a term
            # and not as an orbital. That is how every level of some files came out even.
            parity = get_config_parity(without_unclosed_parent_term(config), hasterm=False)

            levelname = "{:}_{:d}{:}{:}{:}_id={:}".format(
                energylevel.levelname,
                energylevel.twosplusone,
                lchars[energylevel.l],
                # the name keeps the old even/odd letter where the parity is unknown. So
                # adata.txt does not depend on a distinction that the parity column now makes.
                ["e", "o"][parity if parity is not None else 0],
                "" if ls_resolved else f"[{int(2 * xj):d}/2]",
                energylevel.adas_id,
            )

            energylevel = energylevel._replace(parity=parity, levelname=levelname)
            energylevels.append(energylevel)

            # the transition and upsilon tables use these file indices and the rest of the code
            # looks up id n at index n - 1. A non-contiguous file would therefore misattach every
            # transition. Not an assert: input validation must survive python -O.
            if energylevel.adas_id != len(energylevels):
                msg = (
                    f"adf04 file index {energylevel.adas_id} found at position {len(energylevels)} in {filepath}."
                    " The file indices must be contiguous and start at 1."
                )
                raise ValueError(msg)

        temperature_values = _read_adf04_temperatures(fleveltrans.readline(), filepath)

        # ADAS writes the other processes with a letter in column 1: R for recombination, S and I
        # for ionisation, P for proton impact. A comment line starts with a letter too. A blank
        # line is not a bad row, so the counter skips it.
        collision_lines: list[str] = []
        skipped_rows = 0
        blockended = False
        for line in fleveltrans:
            firstfield = adf04_first_field(line)
            if firstfield == adf04_section_end:
                blockended = True
                break
            if not firstfield:
                continue
            # The comment lines come after the data. The Co III file of Tyndall gives them with no
            # -1 row before them, so the first comment line also ends the collision block.
            if firstfield[0] == "C":
                blockended = True
                break
            if firstfield[0].isalpha():
                skipped_rows += 1
                continue
            collision_lines.append(line)
        if not blockended:
            msg = (
                f"The collision block of {filepath} ends with no -1 row and no comment line. The file is"
                " incomplete, for example after a download that stopped."
            )
            raise ValueError(msg)

        nearest_index = min(
            range(len(temperature_values)), key=lambda index: abs(temperature_values[index] - electrontemperature)
        )
        log_comment(
            flog,
            ("transitiondata",),
            f"The collision strengths are the values at {temperature_values[nearest_index]:.0f} K. The collision data"
            f" file gives these temperatures [K]: {', '.join(f'{t:.10g}' for t in temperature_values)}.",
        )

        specification_rows, wide_rows = adf04_rows_in_each_layout(collision_lines, len(energylevels))
        # the layout of the specification wins if the two counts are equal
        index_width = adf04_wide_index_width if wide_rows > specification_rows else adf04_index_width
        if index_width != adf04_index_width:
            log_comment(
                flog,
                ("transitiondata",),
                f"The reader takes each file index of a collision row from {index_width} columns (2i5). The adf04"
                " specification gives a1,i3,i4 for the process code and the two file indices.",
            )
        other_layout_rows = min(specification_rows, wide_rows)
        if other_layout_rows:
            other_index_width = adf04_index_width + adf04_wide_index_width - index_width
            log_comment(
                flog,
                ("transitiondata",),
                f"WARNING: {other_layout_rows:d} collision rows are in the other layout, with each file index in"
                f" {other_index_width} columns. The reader uses one layout for a file, so it does not read these rows.",
            )
        row_prefix_width = 2 * index_width
        upper_file_index, lower_file_index = adf04_file_index_columns(index_width, len(energylevels))

        # A split at whitespace fails where two values touch, for example "2.81-01-3.01-02".
        # A cut of only the wanted fields needs about a third of the memory of a cut of every
        # line into all of its columns.
        upsilon_offset = row_prefix_width + adf04_value_width * (1 + nearest_index)
        has_indices = pl.col("upper").is_not_null() & pl.col("lower").is_not_null()
        # A row that stops before the selected temperature has no upsilon there. It is a good
        # row, and the caller takes its A-value.
        upsilon_field = fixed_width_column(upsilon_offset, adf04_value_width)
        is_short = has_indices & (upsilon_field.str.len_chars() == 0)
        # Fortran fills a field with asterisks if the value does not fit. Such a row is in the fixed
        # columns, so its A-value is good. Without this, the radiative line of the row would depend
        # on the selected temperature.
        is_overflow = has_indices & upsilon_field.str.contains(r"^\*+$")
        # The A-value of such a row is a null, so the caller makes no radiative line from the row.
        is_avalue_overflow = has_indices & fixed_width_column(row_prefix_width, adf04_value_width).str.contains(
            r"^\*+$"
        )
        rowcount = len(collision_lines)
        collisiondf = (
            pl.LazyFrame({"line": collision_lines}, schema={"line": pl.String})
            .with_columns(
                upper_file_index.alias("upper"),
                lower_file_index.alias("lower"),
                adf04_float(row_prefix_width, adf04_value_width).alias("avalue"),
                adf04_float(upsilon_offset, adf04_value_width).alias("upsilon"),
            )
            # The caller makes a transition from each row of this frame, so a row that the reader
            # cannot parse must not be in it.
            .filter(is_short | is_overflow | (has_indices & pl.col("upsilon").is_not_null()))
            .select(
                "upper",
                "lower",
                "avalue",
                "upsilon",
                is_overflow.alias("overflow"),
                is_avalue_overflow.alias("avalue_overflow"),
            )
            .collect()
        )
        unreadable_rows = rowcount - collisiondf.height
        # A level pair keeps its first row, so that its A-value and its upsilon come from one row.
        # ARTIS adds the A-values of two rows of one pair, so a repeated row would double the line.
        isfirst = pl.struct(
            first=pl.min_horizontal("lower", "upper"), second=pl.max_horizontal("lower", "upper")
        ).is_first_distinct()
        repeated_rows = collisiondf.filter(~isfirst)
        if not repeated_rows.is_empty():
            upper, lower = repeated_rows.select("upper", "lower").row(0)
            log_comment(
                flog,
                ("transitiondata",),
                f"WARNING: {repeated_rows.height:d} collision rows of {Path(filepath).name} repeat the level pair of an"
                f" earlier row. The reader keeps the first row of each pair. The first repeat has the file indices"
                f" {lower} -> {upper}.",
            )
            collisiondf = collisiondf.filter(isfirst)
        overflow_rows = collisiondf.filter("overflow")
        avalue_overflow_rows = collisiondf.filter("avalue_overflow")
        collisiondf = collisiondf.drop("overflow", "avalue_overflow")
        goodrows = collisiondf.drop_nulls(subset=["upsilon"])
        short_rows = collisiondf.height - goodrows.height - overflow_rows.height
        if rowcount and collisiondf.is_empty():
            msg = (
                f"The reader could not parse any of the {rowcount} collision rows of {filepath}. The reader accepts"
                " two layouts of a collision row and uses one layout for a file. The first layout is the fixed columns"
                ' of the adf04 specification (a1,i3,i4,16e8.2), with the process code " ", "1", "2" or "3". The second'
                " layout has each file index in 5 columns and no process code (2i5,16e8.2)."
            )
            raise ValueError(msg)

        # a negative value would be the mark of the writer for "forbidden, no value" (output.resolve_coll_str())
        negative = goodrows.filter(pl.col("upsilon") < 0.0)
        if not negative.is_empty():
            upper, lower, _, upsilon = negative.row(0)
            msg = (
                f"{filepath} gives {negative.height} negative effective collision strengths at the selected"
                f" temperature, for example {upsilon} for the file indices {lower} -> {upper}"
            )
            raise ValueError(msg)

        upsilons = sorted_file_index_pairs(
            goodrows.select("lower", "upper", "upsilon"), len(energylevels), "collision strength", filepath
        )

        # the file index starts at one; level ids are zero-based in memory
        dfupsilon = upsilons.select(
            lowerlevel=pl.col("lower") - 1, upperlevel=pl.col("upper") - 1, upsilon=pl.col("upsilon")
        )

    log_and_print(flog, f"The reader got {len(energylevels):d} levels.")
    if skipped_rows:
        log_comment(
            flog,
            ("transitiondata",),
            f"The reader skipped {skipped_rows:d} collision rows that are not an electron impact excitation.",
        )
    if unreadable_rows:
        log_comment(
            flog, ("transitiondata",), f"The reader skipped {unreadable_rows:d} collision rows that it could not parse."
        )
    if not avalue_overflow_rows.is_empty():
        upper, lower = avalue_overflow_rows.select("upper", "lower").row(0)
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: {avalue_overflow_rows.height:d} collision rows have asterisks in place of the A-value, so they"
            f" give no radiative line. The first has the file indices {lower} -> {upper}.",
        )
    # the first of the two messages below gets this text, so the log has it one time
    no_upsilon = "no collision row has an upsilon at the selected temperature. " if dfupsilon.is_empty() else ""
    if not overflow_rows.is_empty():
        upper, lower = overflow_rows.select("upper", "lower").row(0)
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: {no_upsilon}{overflow_rows.height:d} collision rows have asterisks in place of the value at"
            " the selected temperature, so they give no collision strength."
            f" The first has the file indices {lower} -> {upper}.",
        )
        no_upsilon = ""
    if short_rows:
        warning = f"WARNING: {no_upsilon}" if no_upsilon else ""
        log_comment(
            flog,
            ("transitiondata",),
            f"{warning}{short_rows:d} collision rows have no value at the selected temperature.",
        )

    return ionization_energy_ev, energylevels, dfupsilon, collisiondf


def sorted_file_index_pairs(dfpairs: pl.DataFrame, levelcount: int, kind: str, filepath) -> pl.DataFrame:
    """Put the lower file index first in each pair, and check that each pair connects two levels of the file.

    dfpairs has the file indices "lower" and "upper", which start at 1, and other columns, which do
    not change. A file does not always give the lower level first. kind names the rows in the
    message, for example "transition". A raise rather than an assert: this validates an input file,
    and the check must survive python -O.

    A missing file index, or a file index below 1 or above levelcount, names no level. Two equal
    file indices name a transition from a level to itself. The writer would stop at such a
    transition only after adata.txt holds the ion.
    """
    if dfpairs.select(pl.any_horizontal(pl.col("lower", "upper").is_null()).any()).item():
        msg = f"A {kind} row in {filepath} has no file index for one of its two levels"
        raise ValueError(msg)
    dfsorted = dfpairs.with_columns(
        lower=pl.min_horizontal("lower", "upper"), upper=pl.max_horizontal("lower", "upper")
    )
    badrows = dfsorted.filter(
        (pl.col("lower") < 1) | (pl.col("upper") > levelcount) | (pl.col("lower") == pl.col("upper"))
    )
    if not badrows.is_empty():
        lower, upper = badrows.select("lower", "upper").row(0)
        if lower == upper and 1 <= lower <= levelcount:
            msg = f"{kind} in {filepath} has the same file index {lower} for the two levels"
        else:
            msg = f"{kind} file indices {lower}, {upper} in {filepath} are outside the file's {levelcount} levels"
        raise ValueError(msg)
    return dfsorted


def adas_transitions_frame(levelcount: int, dfpairs: pl.DataFrame, filepath) -> pl.DataFrame:
    """Validate the radiative transition rows and return the transitions with zero-based level ids.

    dfpairs has the file indices "upper" and "lower", which start at 1, and the A-value "avalue".
    sorted_file_index_pairs() puts the lower level first, as for the collision pairs of read_adf04().
    A reversed pair would give a transition that the upsilon join misses.
    """
    dfsorted = sorted_file_index_pairs(dfpairs.select("lower", "upper", A="avalue"), levelcount, "transition", filepath)
    # the file numbers levels from one; level ids are zero-based in memory
    return dfsorted.select(lowerlevel=pl.col("lower") - 1, upperlevel=pl.col("upper") - 1, A=pl.col("A"))


def read_photoionizations(atomic_number, ion_stage, dfenergylevels, args, flog) -> PhixsData:
    """Read the cross sections of an ion of the "adas" handler. Only Co III, with its QUB levels, has data."""
    fill_arrays = phixs_fillers.get((atomic_number, ion_stage))
    return _read_qub_phixs(fill_arrays, atomic_number, ion_stage, dfenergylevels.height, args, flog)


def read_cmfgen_qubphixs_photoionizations(atomic_number, ion_stage, dfenergylevels, args, flog) -> PhixsData:
    """Read the cross sections of an ion of the "cmfgen_qubphixs" handler.

    The levels of such an ion come from CMFGEN. Co II has QUB cross sections for those levels. Each
    other ion takes the CMFGEN phot files.
    """
    if (atomic_number, ion_stage) == (27, 2):
        log_source(flog, ("phixsdata",), "the cross sections", qub_cobalt_phixs_description)
        channels = read_co2_phixs_channels(atomic_number, ion_stage, args, flog)
        levelcount = dfenergylevels.height
        # zeros and empty lists until resolve_phixs_channels() fills them, after the run reads Co III
        return PhixsData(
            np.zeros((levelcount, args.nphixspoints)),
            np.full(levelcount, np.nan),
            targetfractions=[[] for _ in range(levelcount)],
            channels=channels,
        )
    return readhillierdata.read_phixs_tables(atomic_number, ion_stage, dfenergylevels, args, flog)


def read_adas_levels_and_transitions(atomic_number, ion_stage, flog, args):
    """Read one ion from an adf04 file, or from the QUB Co data.

    args gives -electrontemperature, which picks the tabulated collision strengths.

    The function reads the per-ion adf04 files, the Co III files in the co_tyndall directory, and
    the single level of Co IV. The Co III and the Co IV data have their own layouts. It also
    returns the effective collision strengths as a frame of base.upsilon_schema.
    """
    # the plain name, not the found path: read_adf04() logs the name that it receives. The
    # tested log file carries the plain name for a plain file and for a compressed file.
    atom_filepath = adaspath / f"{atomic_number}_{ion_stage}.adf04"

    origin = ion_origins.get((atomic_number, ion_stage)) or ion_origins.get((atomic_number, None))

    if (atomic_number == 27) and (ion_stage == 3):
        # Co III takes its A-values from a separate file, so the collision rows are not needed
        ionization_energy_ev, adas_energylevels, dfupsilon, _ = read_adf04(
            tyndall_co3_path / "adf04_v1",
            flog,
            args.electrontemperature,
            atomic_number,
            ion_stage,
            contents="The levels and the collision strengths",
            origin=origin,
        )
        # The header of adf04_v1 gives 330397 cm^-1 (40.96 eV). NIST and the CMFGEN data of Co III
        # give 33.50 eV, so the header value is wrong.
        ionization_energy_ev = nist_ionization_energy_ev(atomic_number, ion_stage, flog)

        transitionfile = tyndall_co3_path / "adf04rad_v1"
        log_comment(
            flog, ("transitiondata",), f"The transitions come from {path_in_data_folder(transitionfile, adasfolder)}."
        )
        pairrows: list[tuple[int, int, float]] = []
        with xopen_check_extension(transitionfile) as ftrans:
            for linenumber, line in enumerate(ftrans, start=1):
                row = line.split()
                try:
                    pairrow = (int(row[0]), int(row[1]), float(row[2]))
                except (IndexError, ValueError) as exc:
                    msg = f"Line {linenumber} of {transitionfile} does not hold two file indices and an A-value: {line.rstrip()!r}"
                    raise ValueError(msg) from exc
                if pairrow[2] > 2e-30:
                    pairrows.append(pairrow)
        try:
            dfpairs = pl.DataFrame(
                pairrows, schema={"upper": pl.Int64, "lower": pl.Int64, "avalue": pl.Float64}, orient="row"
            )
        except pl.exceptions.ComputeError as exc:
            msg = f"{transitionfile} has a file index that is too large for a 64-bit integer"
            raise ValueError(msg) from exc
        adas_transitions = adas_transitions_frame(len(adas_energylevels), dfpairs, transitionfile)

    elif (atomic_number == 27) and (ion_stage == 4):
        # one level, the 3d6 5D4 ground state, with g = 2J + 1 as read_adf04() derives it
        adas_energylevels: list[ADASEnergyLevel] = [ADASEnergyLevel("groundstate", 1, 5, 2, 4.0, 0.0, 2 * 4.0 + 1, 0)]
        log_comment(
            flog,
            ("adata", "transitiondata"),
            "The reader holds the single level of Co IV, with no transition. No file gives it.",
        )
        adas_transitions = pl.DataFrame(schema=empty_transitions_schema)
        dfupsilon = pl.DataFrame(schema=upsilon_schema)
        ionization_energy_ev = nist_ionization_energy_ev(atomic_number, ion_stage, flog)

    elif find_file_check_extension(atom_filepath) is not None:
        # the same test that extend_ion_list() makes when it discovers these ions with a glob of
        # adaspath. So an adf04 file that discovery registers is one that this reader accepts.
        ionization_energy_ev, adas_energylevels, dfupsilon, collisiondf = read_adf04(
            atom_filepath, flog, args.electrontemperature, atomic_number, ion_stage, origin=origin
        )

        # a radiative transition is a collision row with an A-value, and read_adf04() returns only
        # the rows with both file indices. The width of a line does not identify such a row, because
        # a row can be one character shorter than the widest. adas_transitions_frame() sorts each
        # pair of file indices, so a file that gives the two columns in the opposite order needs no
        # special case here. The W II file does that.
        adas_transitions = adas_transitions_frame(
            len(adas_energylevels), collisiondf.filter(pl.col("avalue") > 2e-30), atom_filepath
        )

    else:
        msg = f"No ADAS data available for Z={atomic_number} ion_stage {ion_stage} (no file {atom_filepath})"
        raise ValueError(msg)

    log_and_print(flog, f"The reader got {len(adas_transitions):d} transitions.")

    return ionization_energy_ev, adas_energylevels, adas_transitions, dfupsilon


def read_photo_input(filepath: Path) -> list[tuple[int, int, int, int]]:
    """Read the quantum numbers of the target states from the file photo_input of the QUB data of Co II.

    The first line of photo_input gives the count of the target states. One line for each target
    follows, with its index, 2S + 1, L, 2J and the parity (0 for even). The function gives
    (2S + 1, L, 2J, parity) of each target, in the order of the file. The columns of the cross
    section files have the same order.
    """
    with xopen_check_extension(filepath, encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    try:
        ntargets = int(lines[0].split()[0])
        rows = [
            [int(field) for field in line.split("!", maxsplit=1)[0].split()[:5]] for line in lines[1 : 1 + ntargets]
        ]
    except (IndexError, ValueError) as exc:
        msg = f"artisatomic cannot read the target states of {filepath}: {exc}"
        raise ValueError(msg) from exc
    # not an assert: this validates an input file. A wrong index gives each column a wrong target.
    if len(rows) != ntargets or any(len(row) != 5 or row[0] != index for index, row in enumerate(rows, start=1)):
        msg = f"{filepath} does not give the {ntargets} target states that its first line declares, with the indices 1 to {ntargets}."
        raise ValueError(msg)
    return [(twosplusone, l, twoj, parity) for _, twosplusone, l, twoj, parity in rows]


def read_co2_phixs_channels(atomic_number, ion_stage, args, flog) -> PhixsChannels:
    """Read the QUB cross sections of Co II for each target channel. The tables are for the CMFGEN levels of Co II.

    Each file has the photon energy and one column for each target state of photo_input. The
    function reads each column. phixs.resolve_phixs_channels() gives each channel its level of
    Co III. It then gives the table and the fractions of each level, and applies the cut of the
    weak targets.

    The threshold of a target channel is the first energy of its column with a cross section, as in
    the downsample. ARTIS takes the threshold of a target from the level energies, which are 1 to 3%
    higher. With those thresholds, a fraction is different by about 0.001 at the default temperature.
    """
    log_comment(
        flog,
        ("phixsdata",),
        f"The cross sections come from the files 1 to 8 in {path_in_data_folder(tyndall_co3_path, adasfolder)}."
        " The file photo_input in that folder gives the quantum numbers of the target state of each target channel.",
    )
    quantumnumbers = read_photo_input(tyndall_co3_path / "photo_input")
    ntargets = len(quantumnumbers)
    # the name of a cross section file is the level's number in the source data, which counts from one
    filenames = [tyndall_co3_path / f"{lowerlevelid + 1:d}.gz" for lowerlevelid in range(8)]
    # One space separates the columns, and every field is a number. So a null means that
    # the columns are not where the read expects them.
    columnnames = ["energy", *(f"target{column}" for column in range(1, ntargets + 1))]

    def read_table(filename: Path) -> pl.DataFrame:
        try:
            lazytable = pl.scan_csv(filename, separator=" ", has_header=False, infer_schema_length=0)
            columncount = len(lazytable.collect_schema())
            table = (
                lazytable.select(
                    pl.nth(column).cast(pl.Float64).alias(name) for column, name in enumerate(columnnames)
                ).collect()
                if columncount == len(columnnames)
                else None
            )
        except (pl.exceptions.PolarsError, OSError) as exc:
            # The error does not name the file. The first line of a polars error gives the cause.
            msg = (
                f"artisatomic cannot read the energy and the {ntargets} target columns of {filename}:"
                f" {str(exc).partition(chr(10))[0]}"
            )
            raise ValueError(msg) from exc
        # not an assert: this validates the input files. With more columns than photo_input
        # declares, the reader would leave the cross sections of the other targets out. With fewer
        # columns, some targets of photo_input have no column.
        if table is None:
            msg = (
                f"{filename} has {columncount - 1} target columns, and photo_input declares {ntargets} target states."
                " The two files do not belong to the same data set."
            )
            raise ValueError(msg)
        return table

    # The threads read the files at the same time. The loop takes the tables in file order, so the
    # first bad file in that order stops the run.
    with ThreadPoolExecutor(max_workers=len(filenames)) as executor:
        tablereads = [executor.submit(read_table, filename) for filename in filenames]
    reducedtables: dict[int, dict[int, npt.NDArray[np.float64]]] = {}
    thresholds_ryd: dict[int, dict[int, float]] = {}
    for lowerlevelid, (filename, tableread) in enumerate(zip(filenames, tablereads, strict=True)):
        log_and_print(
            flog,
            f"The cross sections of level {lowerlevelid + 1} come from {path_in_data_folder(filename, adasfolder)}.",
        )
        photdata = tableread.result()
        # a missing value means that the columns are not in their expected positions
        check_no_nulls(photdata, str(filename))
        # A cross section is never negative. polars reads "nan" as a number, and a NaN is not below
        # zero, so the count also finds each value that is not finite.
        nbad = photdata.select(
            pl.sum_horizontal(((pl.col(name) < 0.0) | ~pl.col(name).is_finite()).sum() for name in columnnames)
        ).item()
        if nbad > 0:
            msg = (
                f"{filename} has {count_text(nbad, 'negative or non-finite value')} in the energy column and the"
                f" {ntargets} target columns."
            )
            raise ValueError(msg)
        energies = photdata["energy"].to_numpy()
        phixstables = {}
        for channel in range(ntargets):
            values = photdata[columnnames[channel + 1]].to_numpy()
            ispositive = values > 0.0
            if not ispositive.any():
                log_detail(
                    flog,
                    ("phixsdata",),
                    "target channel with no positive cross section",
                    f"Level {lowerlevelid + 1} has no positive cross section to the target channel {channel + 1}.",
                )
                continue
            # The first row with a cross section above zero is the threshold of the target channel. The
            # downsample reads the first energy of a table as its threshold.
            phixstables[channel] = np.column_stack((energies[ispositive], values[ispositive]))

        thresholds_ryd[lowerlevelid] = {channel: float(table[0, 0]) for channel, table in phixstables.items()}
        reducedtables[lowerlevelid] = reduce_phixs_tables(
            phixstables,
            args.optimaltemperature,
            args.nphixspoints,
            args.phixsnuincrement,
            interpolation=args.phixsinterpolation,
            label=f"{ion_label(atomic_number, ion_stage)} QUB level id {lowerlevelid}",
        )
    return PhixsChannels(
        quantumnumbers,
        reducedtables,
        thresholds_ryd,
        args.optimaltemperature,
        args.phixsnuincrement,
        args.phixsinterpolation,
    )


def _fill_co3_phixs(
    atomic_number,
    ion_stage,
    levelcount: int,
    args,
    flog,
    photoionization_crosssections,
    photoionization_targetfractions,
) -> None:
    """Fill the arrays with the QUB cross sections of Co III. The table is for the QUB levels of Co III."""
    # photoionise to a single level ion

    phixsvalues_const = [
        9.3380692,
        7.015829602,
        5.403975231,
        4.250372872,
        3.403086443,
        2.766835319,
        2.279802051,
        1.900685772,
        1.601177846,
        1.361433037,
        1.16725865,
        1.008321909,
        0.8769787,
        0.76749151,
        0.675496904,
        0.597636429,
        0.531296609,
        0.474423066,
        0.425385805,
        0.382880364,
        0.345854415,
        0.313452694,
        0.284975256,
        0.259845541,
        0.237585722,
        0.217797532,
        0.200147231,
        0.184353724,
        0.17017913,
        0.157421217,
        0.145907331,
        0.135489462,
        0.126040239,
        0.117449648,
        0.109622338,
        0.102475382,
        0.095936439,
        0.089942202,
        0.084437113,
        0.079372279,
        0.074704554,
        0.070395769,
        0.066412076,
        0.062723384,
        0.059302883,
        0.056126637,
        0.053173226,
        0.050423446,
        0.047860046,
        0.045467498,
        0.043231802,
        0.041140312,
        0.039181587,
        0.037345256,
        0.035621907,
        0.034002983,
        0.032480693,
        0.031047932,
        0.029698215,
        0.028425611,
        0.027224692,
        0.026090478,
        0.025018404,
        0.02400427,
        0.023044216,
        0.022134683,
        0.021272391,
        0.020454314,
        0.019677652,
        0.018939819,
        0.018238416,
        0.017571225,
        0.016936183,
        0.016331377,
        0.01575503,
        0.015205486,
        0.014681206,
        0.014180754,
        0.013702792,
        0.013246071,
        0.012809423,
        0.012391758,
        0.011992055,
        0.011609359,
        0.011242775,
        0.010891464,
        0.010554639,
        0.010231561,
        0.009921535,
        0.009623909,
        0.009338069,
        0.009063438,
        0.008799471,
        0.008545656,
        0.00830151,
        0.008066575,
        0.007840423,
        0.007622646,
        0.00741286,
        0.007210703,
    ]

    # The table has 100 points from 1.0 to 10.9 times the threshold. The stop of 10.95 makes
    # arange produce all 100 grid points. A stop of 10.9 produced 99 points, and the strict flag
    # then dropped the table's last point.
    # The downsample takes the first column in Rydberg. The weight of a bin depends on the
    # energy of the photon, and not on its ratio to the threshold. The threshold of the ground
    # quartet is the ionisation energy of Co III (33.50 eV in the NIST table). The levels of the
    # quartet lie within 0.23 eV of each other (1866.8 cm^-1), so the one table covers each of them.
    # The downsample runs also for the grid of the table itself. Every table of the output file
    # holds weighted averages, as the file comment says. The point values of the table are not
    # those averages.
    threshold_ryd = get_nist_ionization_energies_ev()[atomic_number, ion_stage] / ryd_to_ev
    dict_phixstable = {
        "gs": np.array(list(zip(np.arange(1.0, 10.95, 0.1) * threshold_ryd, phixsvalues_const, strict=True)))
    }
    phixsvalues = reduce_phixs_tables(
        dict_phixstable,
        args.optimaltemperature,
        args.nphixspoints,
        args.phixsnuincrement,
        interpolation=args.phixsinterpolation,
        label=f"{ion_label(atomic_number, ion_stage)} QUB constant table",
    )["gs"]

    log_comment(
        flog,
        ("phixsdata",),
        "The reader holds one cross section table for the ground quartet of Co III. Each higher level gets a table"
        " of zeros.",
    )
    # unlike the Co II branch above, every level deliberately gets a phixs entry. The ground
    # quartet gets the tabulated cross section, and the higher levels get an explicit
    # all-zero table.
    for levelid in range(levelcount):
        photoionization_targetfractions[levelid] = [(0, 1.0)]  # the upper ion's ground state
        if levelid < 4:
            photoionization_crosssections[levelid] = phixsvalues


# The function that fills the cross sections of each ion of the "adas" handler that has data. The
# check before a run reads the keys: each other ion below the top ion gets the hydrogenic estimate.
phixs_fillers = {(27, 3): _fill_co3_phixs}


def _read_qub_phixs(fill_arrays, atomic_number, ion_stage, levelcount: int, args, flog) -> PhixsData:
    """Read the photoionisation cross sections for one ion, downsampled onto the output grid.

    Returns the cross sections, the threshold energies and the upper-ion target fractions per
    level, all indexed by zero-based level id. Levels with no data keep an empty target list,
    which is how write_phixs_data() knows to skip them.

    fill_arrays is None for an ion with no QUB data. Such an ion gets the empty arrays, not
    zero-filled ones. The caller reads an empty cross section array as "no data", and then applies
    the hydrogenic estimate.
    """
    if fill_arrays is None:
        log_comment(
            flog,
            ("phixsdata",),
            "The ADAS data has no photoionisation cross sections for this ion.",
        )
        return PhixsData(np.empty((0, args.nphixspoints)), np.empty(0), targetfractions=[])
    log_source(flog, ("phixsdata",), "the cross sections", qub_cobalt_phixs_description)
    photoionization_crosssections = np.zeros((levelcount, args.nphixspoints))
    photoionization_targetfractions: list[list[tuple[int, float]]] = [[] for _ in range(levelcount)]
    photoionization_thresholds_ev = np.full(levelcount, np.nan)
    fill_arrays(
        atomic_number,
        ion_stage,
        levelcount,
        args,
        flog,
        photoionization_crosssections,
        photoionization_targetfractions,
    )
    return PhixsData(
        photoionization_crosssections, photoionization_thresholds_ev, targetfractions=photoionization_targetfractions
    )


def get_level_valence_n(levelname: str) -> int | None:
    """Principal quantum number of the valence electron, read from an ADAS level name.

    Returns None for a name that it cannot parse. The caller, match_hydrogenic_phixs(), then
    gives the level no estimate and writes a warning to the log file.

    Kept separate from the other readers' versions. Each data source names its levels
    differently, so a shared parser would have to guess the convention of each name.
    """
    namesplit = levelname.split("_")
    # lower(): adf04 writes some orbitals in upper case ('3S2 3P6 3D5 4P1'), and the orbital
    # tests below compare against the lower-case orbital letters only
    part = namesplit[0].strip().lower()
    # `part` is empty for a name that starts with '_'. The removal of a parent term at the end of
    # the name below can empty it too. So test it again before every part[-1], which prevents an IndexError.
    if len(namesplit) < 2 or not part:
        return None

    if part[-1] == ")" and "(" in part:
        part = part[: part.rfind("(")]
    part = without_unclosed_parent_term(part)

    if not part:
        return None

    if part[-1] not in lchars_lower:
        # the last character must be the number of electrons in the orbital: remove it
        if not part[-1].isdigit():
            return None
        part = part.rstrip(string.digits)
    if not part:
        return None
    valenceorbital = part[-1]
    part = part.strip(lchars_lower)

    # the last run of digits of the label, with the character in front of it. The pattern
    # matches digits only, which split_count_and_n() requires.
    nmatch = re.search(r"(\D?)(\d+)$", part)
    if nmatch is None:
        return None

    # a lower-case orbital letter before the number means that the number is an electron count
    # of the previous orbital, then n. For example, the '24' in '3d24s' is two electrons and
    # n=4. The same rule as readkuruczdata applies, and it also reads '5s111s1' (5s1 11s1) as
    # n = 11. A space in front of the run separates two shells, so the run holds n alone
    return (
        split_count_and_n(nmatch[1], nmatch[2], valenceorbital)
        if nmatch[1] and nmatch[1] in lchars_lower
        else int(nmatch[2])
    )
