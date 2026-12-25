"""Element data, physical constants, and small utilities shared by the data-source readers."""

import atexit
import datetime as dt
import hashlib
import io
import itertools
import math
import multiprocessing as mp
import operator
import os
import re
import secrets
import shlex
import sys
import typing as t
import unicodedata
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

PYDIR = Path(__file__).parent.resolve()

# Read once at import. Every reader that has a test data sample keys its data path on this flag.
# A change to the variable after the import must not redirect only some of the readers.
TESTMODE = os.environ.get("ARTISATOMIC_TESTMODE") == "1"


def _read_atomic_properties() -> tuple[list[str], list[float]]:
    """Read the element symbols and masses from atomic_properties.txt, in atomic number order.

    A plain split of each line reads the file. Every spawned worker imports this module, so
    this function adds no import to that path.
    """
    with (PYDIR / "atomic_properties.txt").open(encoding="utf-8") as fproperties:
        rows = [line.split() for line in fproperties if line.strip() and not line.startswith("#")]
    columns = rows[0]
    symbolcolumn, numbercolumn, masscolumn = columns.index("symbol"), columns.index("number"), columns.index("mass")
    symbols = [row[symbolcolumn] for row in rows[1:]]
    # every element has a mass: an element with no stable isotope has the mass number of its
    # longest-lived isotope. compositiondata.txt gives the mass, and ARTIS divides by it.
    masses = [float(row[masscolumn]) for row in rows[1:]]
    if [int(row[numbercolumn]) for row in rows[1:]] != list(range(1, len(rows))):
        msg = "atomic_properties.txt must list the elements in the order of the atomic number, from Z = 1"
        raise ValueError(msg)
    return symbols, masses


_symbols, _masses = _read_atomic_properties()
elsymbols = ["n", *_symbols]
atomic_weights = ["n", *_masses]


def _roman_numeral(number: int) -> str:
    """Roman numeral of a positive number."""
    result = ""
    for value, letters in (
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        while number >= value:
            result += letters
            number -= value
    return result


# index = ion stage; the empty entry keeps ion stage 1 at index 1. Stages up to 100 cover every
# ion of every element that a data source here holds (the FAC file names go above XX).
roman_numerals = ("", *(_roman_numeral(stage) for stage in range(1, 101)))

# the single copy of each constant for the whole package
ryd_to_ev = 13.605693122994232
hc_in_ev_cm = 0.0001239841984332003
hc_in_ev_angstrom = 12398.419843320025
h_in_ev_seconds = 4.135667696923859e-15
ryd_to_hz = 3289841960250880.5  # equal to ryd_to_ev / h_in_ev_seconds
h_over_kb_in_K_sec = 4.799243073366221e-11
# A = gf / (gf_to_a_coefficient * g_upper * lambda_angstrom^2) with A in s^-1
gf_to_a_coefficient = 1.49919e-16


def split_element_ionstage_str(ionstr: str) -> tuple[int, int]:
    """Split a string like 'FeII' into (atomic_number, ion_stage).

    A split on `ionstr.rstrip("IVX")` destroys the symbols of the elements whose symbols contain
    only those letters: V (vanadium) and I (iodine). Instead find the split point where
    the prefix is an element symbol and the suffix is a Roman numeral. Element symbols have a
    lowercase second letter and Roman numerals are uppercase, so the match is unambiguous.
    """
    for splitpos in range(1, len(ionstr)):
        elsym, ion_stage_roman = ionstr[:splitpos], ionstr[splitpos:]
        if elsym in elsymbols and ion_stage_roman in roman_numerals[1:]:
            return elsymbols.index(elsym), roman_numerals.index(ion_stage_roman)

    msg = f"Could not split '{ionstr}' into an element symbol and a Roman numeral ion stage"
    raise ValueError(msg)


# The id-keyed transition columns write_transition_data() needs, so an empty frame still carries
# them. Name-keyed frames get lowerlevel/upperlevel from add_level_ids_forbidden() instead.
empty_transitions_schema = pl.Schema({"lowerlevel": pl.Int64, "upperlevel": pl.Int64, "A": pl.Float64})

# The level columns that write_adata() and add_level_ids_forbidden() read, for an ion whose reader
# gave no levels at all.
empty_levels_schema = pl.Schema(
    {"levelname": pl.String, "energyabovegsinpercm": pl.Float64, "g": pl.Float64, "parity": pl.Int64}
)

# The effective collision strengths of an ion, with one row for each pair of level ids and the lower
# id first. A negative upsilon is the mark of a reader for a forbidden pair with no value (see
# output.resolve_coll_str()).
upsilon_schema = pl.Schema({"lowerlevel": pl.Int64, "upperlevel": pl.Int64, "upsilon": pl.Float64})


def upsilon_frame(upsilons: dict[tuple[int, int], float]) -> pl.DataFrame:
    """Convert upsilon values, keyed by a (lower, upper) pair of level ids, to a frame of upsilon_schema."""
    return pl.DataFrame(
        {
            "lowerlevel": [lower for lower, _ in upsilons],
            "upperlevel": [upper for _, upper in upsilons],
            "upsilon": list(upsilons.values()),
        },
        schema=upsilon_schema,
    )


class EnergyLevel(t.NamedTuple):
    """One energy level of a data set that gives no other per-level column."""

    levelname: str
    energyabovegsinpercm: float
    g: float
    parity: int | None  # None where the data set gives no parity


class Transition(t.NamedTuple):
    """One bound-bound transition, keyed by zero-based level id."""

    lowerlevel: int
    upperlevel: int
    A: float


class PhixsChannels(t.NamedTuple):
    """The cross sections of one ion by target channel, for a data source that gives each target its quantum numbers.

    The QUB files of Co II give one column for each target state of Co III. Such a column is a
    target channel. A separate file gives 2S + 1, L, 2J and the parity of each target state.

    The reader cannot know the level ids of the upper ion, because the run reads that ion later.
    The user can also select a different handler for that ion. phixs.resolve_phixs_channels()
    matches the target channels to the levels after the run reads the upper ion. The cut of the
    weak targets is a part of that step.
    """

    # (2S + 1, L, 2J, parity) of each target channel, in the order of the source
    quantumnumbers: list[tuple[int, int, int, int]]
    # level id of the lower ion -> index of the target channel -> reduced table. A target channel
    # with no positive cross section has no entry.
    reducedtables: dict[int, dict[int, npt.NDArray[np.float64]]]
    # level id of the lower ion -> index of the target channel -> threshold energy in Rydberg. The
    # difference of two thresholds of one level is the difference of the two target energies.
    thresholds_ryd: dict[int, dict[int, float]]
    # The options of the downsample that made the reduced tables. The weights of
    # phixs.combine_phixs_routes_by_rate() are correct only with the same options.
    optimaltemperature: float
    phixsnuincrement: float
    interpolation: t.Literal["linear", "classic"]


class PhixsData(t.NamedTuple):
    """The photoionisation cross sections of one ion, indexed by zero-based level id.

    A data source with no cross sections for the ion gives empty arrays, not zero-filled ones. The
    function iondata.read_ion_data() reads an empty cross section array as "no data" and applies the
    hydrogenic estimate. A reader gives the targets of a level in one of three forms. CMFGEN names
    the upper ion's levels with their fractions, and get_photoiontargetfractions() resolves the
    names after the run reads the upper ion. The ADAS reader gives the upper ion's level ids with their
    fractions for Co III, and the channels of PhixsChannels for Co II.
    """

    crosssections: npt.NDArray[np.float64]  # (levelcount, nphixspoints), in Mb
    thresholds_ev: npt.NDArray[np.float64]  # (levelcount,)
    targetconfigs: list[list[tuple[str, float]] | None] | None = None
    targetfractions: list[list[tuple[int, float]]] | None = None
    # the third form of the targets (see PhixsChannels). The cross sections are then zero until
    # phixs.resolve_phixs_channels() fills them.
    channels: PhixsChannels | None = None


def output_xgrid(nphixspoints: int, phixsnuincrement: float) -> npt.NDArray[np.float64]:
    """Build the nu/nu_edge grid of a cross section table after the downsample.

    The grid holds nphixspoints + 1 points. The output has one value for each of the first
    nphixspoints points. The last point closes the interval of the last value in classic mode.
    """
    return np.linspace(1.0, 1.0 + phixsnuincrement * (nphixspoints + 1), num=nphixspoints + 1, endpoint=False)


def phixs_nu_cubed_tail[EnergyType: (float, npt.NDArray[np.float64])](
    sigma_last: float, energy_last: float, energy: EnergyType
) -> EnergyType:
    """Extrapolate a photoionisation cross section above the last energy of its table.

    A table ends where its data ends, and the cross section above that energy falls as nu^-3.
    CMFGEN extrapolates a tabulated type with the same law (sub_phot_gen.f line 375).
    reduce_phixs_tables_worker() applies it past the end of an input table. Every reader of a
    reduced table above its last grid point must apply it too.
    """
    return sigma_last * (energy_last / energy) ** 3


# A transition this strong is an electric dipole (E1) line, whatever the level names say.
# strength_asserts_e1() in output.py applies the cuts to the delta J rule and to the LS rules. Below
# them, a line that breaks a rule is a forbidden line. The source then gives the line a small
# strength, which agrees with the label. The Kurucz reader uses min_f_asserts_e1 to find a label
# with a wrong parity.
#
# The two need their own values because they are not the same quantity. f has no units. A is a
# rate in s^-1 that spans many decades. Neither cut is a law of physics. A weak E1 line can lie
# well below either cut (an intercombination line, or one between high levels). A strong magnetic
# dipole (M1) or electric quadrupole (E2) line in a highly charged ion can lie above the A cut.
#
# Neither cut lies in a gap of the data. In gfall, the E2 line of C IV from 2s 2S to 3d 2D has
# f = 1.8e-5 and A = 6.3e5 s^-1. In the Co III data of Queen's University Belfast, the lines between
# two levels of the same parity reach A = 1050 s^-1. In the CMFGEN data of F III and O II, 55 lines
# break the delta J rule between two levels of opposite parity. Their f values go from 4.7e-6 to
# 0.69, on both sides of the cut. A line near a cut can thus get the wrong flag, and that is the
# accepted cost.
min_f_asserts_e1 = 1e-4
min_a_asserts_e1 = 1e5


def transition_count_of_level(dftransitions: pl.DataFrame, levelcount: int) -> list[int]:
    """Count the transitions that touch each level, indexed by zero-based level id, for adata.txt.

    Both levels of a transition count, and a level with no transition gets 0. The writer calls
    this on the final transition frame of the ion, after every join and filter, so the counts
    agree with transitiondata.txt. Keyed by id and not by name: a data set can give two levels
    one name, and a name-keyed count merged those levels.
    """
    if dftransitions.is_empty():
        return [0] * levelcount
    levelids = pl.concat([dftransitions["lowerlevel"], dftransitions["upperlevel"]])
    # not an assert: this guards written output, and a level id outside the level list would
    # otherwise raise a bare IndexError below
    if (levelids < 0).any() or (levelids >= levelcount).any():
        msg = f"transitions name level ids {levelids.min()} to {levelids.max()}, but the ion has {levelcount} levels"
        raise ValueError(msg)
    return np.bincount(levelids.to_numpy(), minlength=levelcount).tolist()


def breaks_deltaj_rule(j_a: pl.Expr, j_b: pl.Expr) -> pl.Expr:
    """Give True where an E1 line between two levels with these J values breaks the delta J rule.

    The rule is |delta J| <= 1, and no line from J = 0 to J = 0.
    """
    return ((j_a - j_b).abs() > 1) | ((j_a == 0) & (j_b == 0))


def leveltuples_to_pldataframe(energy_levels) -> pl.DataFrame:
    """Convert a list of level tuples (or a DataFrame) into a DataFrame with a zero-based levelid column.

    Level ids are zero-based everywhere in memory. The write_*() functions apply the 1-based
    numbering of the output files.
    """
    if isinstance(energy_levels, pl.DataFrame):
        dflevels = energy_levels
    elif energy_levels:
        # all rows, and not the first 100: a column that starts with 100 integers would become an
        # integer column and cut a later float, and a column that starts with 100 nulls would raise
        dflevels = pl.DataFrame(energy_levels, infer_schema_length=None)
    else:
        # An empty list carries no column names, and write_adata() selects the level columns
        # by name. An ion with no levels therefore gets the columns that every reader supplies.
        dflevels = pl.DataFrame(schema=empty_levels_schema)

    if "levelid" not in dflevels.columns:
        dflevels = dflevels.with_row_index(name="levelid")

    dflevels = dflevels.with_columns(pl.col("levelid").cast(pl.Int64))

    # Other code indexes the frame by level id, so a reader-supplied levelid must be contiguous
    # and zero-based. Not an assert: input validation must survive python -O.
    if not dflevels["levelid"].equals(pl.int_range(dflevels.height, dtype=pl.Int64, eager=True)):
        msg = "level ids must be contiguous and start at zero"
        raise ValueError(msg)

    return dflevels


def levelid_of_fileindex_map(fileindices: Iterable[t.Any], sourcename: str) -> dict[int, int]:
    """Map each level's index in its source file to its zero-based level id.

    Readers that re-sort their level list by energy need this, because their transitions still
    name their levels by the file's numbering. Pass the file indices in the sorted level order,
    i.e. fileindices[n] is the file index of the level that ended up at level id n.

    A duplicated file index would overwrite its entry and misroute every transition that
    references it. This function rejects the duplicate, so it cannot appear later as a transition
    on the wrong level.
    """
    fileindices = list(fileindices)
    levelid_of_fileindex = {int(fileindex): levelid for levelid, fileindex in enumerate(fileindices)}

    # not an assert: input validation must survive python -O
    if len(levelid_of_fileindex) != len(fileindices):
        msg = (
            f"Duplicate file indices in {sourcename}: {len(fileindices)} levels but only"
            f" {len(levelid_of_fileindex)} unique indices"
        )
        raise ValueError(msg)

    return levelid_of_fileindex


def check_integer_columns(table: pl.DataFrame, columns: Iterable[str], sourcename: str) -> None:
    """Stop the run if a column of file indices does not hold integers.

    A cast to an integer would cut a file index such as 3.5 to 3 without a message. The transition
    would then go to a wrong level.
    """
    for column in columns:
        if not table.schema[column].is_integer():
            msg = (
                f"{sourcename[:1].upper()}{sourcename[1:]} gives the file indices of the column {column} as"
                f" {table.schema[column]} values. A file index must be an integer."
            )
            raise ValueError(msg)


def resolve_transition_levelid_columns(
    dflines: pl.DataFrame,
    lowercolumn: str,
    uppercolumn: str,
    levelid_of_fileindex: dict[int, int],
    sourcename: str,
) -> pl.DataFrame:
    """Resolve the integer file indices of the transitions to zero-based level ids, lower id first.

    The result has the columns lowerlevel and upperlevel, in the row order of dflines. A reader can
    re-sort its levels by energy. A transition can then name its two levels in either order, but
    transitiondata.txt lists the lower id first.

    The function raises on a file index that names no level, and the message names the first such
    row. A reader whose transition file and level file disagree about the file indices (0-based or
    1-based, for example) would otherwise drop every transition. It would then write an empty ion
    without an error. The function also raises on a transition from a level to itself, before
    adata.txt gets the ion.
    """
    check_integer_columns(dflines, (lowercolumn, uppercolumn), sourcename)

    def levelid(column: str) -> pl.Expr:
        return pl.col(column).replace_strict(levelid_of_fileindex, default=None, return_dtype=pl.Int64)

    dflevelids = dflines.select(lowerlevel=levelid(lowercolumn), upperlevel=levelid(uppercolumn))
    unresolved = dflevelids["lowerlevel"].is_null() | dflevelids["upperlevel"].is_null()
    if unresolved.any():
        fileindex_lower, fileindex_upper = dflines.select(lowercolumn, uppercolumn).row(unresolved.arg_true()[0])
        unknown = fileindex_upper if fileindex_lower in levelid_of_fileindex else fileindex_lower
        msg = (
            f"Transition {fileindex_lower} -> {fileindex_upper} in {sourcename} names file index {unknown}."
            f" None of the {len(levelid_of_fileindex)} levels of the level file has that index."
            " The transition file and the level file can disagree about the file indices."
        )
        raise ValueError(msg)

    samelevel = dflevelids["lowerlevel"] == dflevelids["upperlevel"]
    if samelevel.any():
        fileindex = dflines[lowercolumn][samelevel.arg_true()[0]]
        msg = (
            f"Transition {fileindex} -> {fileindex} in {sourcename} names the same level two times."
            " A transition must connect two different levels."
        )
        raise ValueError(msg)

    return dflevelids.select(
        lowerlevel=pl.min_horizontal("lowerlevel", "upperlevel"),
        upperlevel=pl.max_horizontal("lowerlevel", "upperlevel"),
    )


def creation_time_utc() -> str:
    """Give the creation time for the file comments, in UTC, for example 2026-09-21T12:34:56Z.

    The output checksums need files that are the same for each run. ARTISATOMIC_TESTMODE=1
    therefore gives a time of zero, because the checksum recipe sets the test mode. The test mode
    comes first: a build environment can set SOURCE_DATE_EPOCH for its own use.

    Without the test mode, SOURCE_DATE_EPOCH gives the time in seconds since 1970. It is the
    variable of the reproducible builds project
    (https://reproducible-builds.org/specs/source-date-epoch/).
    """
    epoch = "0" if TESTMODE else os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is None:
        creationtime = dt.datetime.now(dt.UTC)
    else:
        try:
            if int(epoch) < 0:
                raise ValueError(epoch)  # ruff: ignore[raise-within-try]
            creationtime = dt.datetime.fromtimestamp(int(epoch), dt.UTC)
        except (ValueError, OverflowError, OSError) as exc:
            msg = f"SOURCE_DATE_EPOCH must be a count of seconds since 1970 as a whole number, not {epoch!r}"
            raise ValueError(msg) from exc
    return creationtime.strftime("%Y-%m-%dT%H:%M:%SZ")


def ion_label(atomic_number: int, ion_stage: int) -> str:
    """Give the label of an ion for the log file and the comment blocks, for example Z=26 Fe II.

    The comment block of an ion and the lines of that ion in the log file use the same label, so
    a user can find one from the other.
    """
    return f"Z={atomic_number} {elsymbols[atomic_number]} {roman_numerals[ion_stage]}"


def log_path(output_folder: str | Path) -> Path:
    """Path of the log file of the run, which all ions share.

    The run empties the file at its start. Each pass of each ion then appends to it, so open it
    in append mode.
    """
    return Path(output_folder, "artisatomiclog.txt")


def log_and_print(flog, strout):
    """Write a line to both stdout and the log file of the run."""
    print(strout)
    flog.write(strout + "\n")


# Older ARTIS releases need compositiondata.txt without comments.
COMMENT_TABLES = ("adata", "transitiondata", "phixsdata")


def empty_comments() -> dict[str, list[str]]:
    """Return an empty list of comment lines for each name in COMMENT_TABLES."""
    return {table: [] for table in COMMENT_TABLES}


class IonLog:
    """The log file of the run during one pass of one ion, and the lines that go into the output files as comments.

    comments has one list of lines for each name in COMMENT_TABLES. The write pass gives the
    dictionary of the read pass, so the two passes fill the same lists.
    """

    def __init__(self, stream: t.TextIO, comments: dict[str, list[str]] | None = None) -> None:
        """Wrap the stream of the log file. Give comments to add to the lists of an earlier pass."""
        self.stream = stream
        self.comments = empty_comments() if comments is None else comments
        # for log_detail(): the place of the count line of each kind of detail line, as
        # (table, kind) -> (index in self.comments[table], count, first line)
        self.detailcounts: dict[tuple[str, str], tuple[int, int, str]] = {}

    def add_comment(self, tables: Iterable[str], text: str) -> None:
        """Record a comment line for each named output file, with no entry in the log file."""
        for table in tables:
            # the indent of a line shows its place in the log, and a comment block has no such order
            self.comments[table].append(text.strip())

    def comment_counts(self) -> dict[str, int]:
        """Return the number of comment lines of each output file, for drop_comments_after()."""
        return {table: len(lines) for table, lines in self.comments.items()}

    def drop_comments_after(self, counts: dict[str, int]) -> None:
        """Remove the comment lines that came after comment_counts() gave these numbers.

        A reader that reads a file a second time calls this first. The lines of the first read
        would otherwise occur two times in the output file.
        """
        for table, count in counts.items():
            del self.comments[table][count:]
        # a count line that went away starts again at zero
        self.detailcounts = {
            key: value for key, value in self.detailcounts.items() if value[0] < len(self.comments[key[0]])
        }

    def add_detail(self, tables: Iterable[str], kind: str, text: str) -> None:
        """Count a detail line of one kind, and keep one comment line for that kind (see log_detail())."""
        for table in tables:
            index, count, firstline = self.detailcounts.get((table, kind), (len(self.comments[table]), 0, text.strip()))
            count += 1
            commentline = firstline if count == 1 else f"{firstline} (the first of {count} such lines in the log file)"
            if index == len(self.comments[table]):
                self.comments[table].append(commentline)
            else:
                self.comments[table][index] = commentline
            self.detailcounts[table, kind] = (index, count, firstline)

    def write(self, text: str) -> int:
        """Write text to the log file."""
        return self.stream.write(text)

    def writelines(self, lines: Iterable[str]) -> None:
        """Write lines to the log file."""
        self.stream.writelines(lines)


def log_comment(flog, tables: Iterable[str], strout: str) -> None:
    """Log a line, and record it as a comment line for each named output file.

    A log that is not an IonLog records nothing, so a caller can give a plain stream.

    Do not record a line that only repeats a number of the header line of the ion. Examples are
    the count of levels, the count of transitions, and the ionisation energy.
    """
    log_and_print(flog, strout)
    if isinstance(flog, IonLog):
        flog.add_comment(tables, strout)


def log_source(flog, tables: Iterable[str], subject: str, description: str) -> None:
    """Log the source of the data, and record it as the "source:" line of the comment blocks.

    Each pass of an ion logs its own source line, so the log file gets a label with the subject,
    for example "the cross sections". The block gets the plain "source:" line that
    write_comment_block() expects. A log that is not an IonLog records nothing.
    """
    log_and_print(flog, f"source of {subject}: {description}")
    if isinstance(flog, IonLog):
        flog.add_comment(tables, f"source: {description}")


def log_detail(flog, tables: Iterable[str], kind: str, strout: str) -> None:
    """Log a detail line that can occur for many levels or transitions of one ion.

    The log file gets each such line. The comment block gets one line for each kind: the first
    line, and the count of the lines of that kind. A block thus stays short, and it still shows
    each kind of detail that the log file holds. kind is a short name that the lines of one kind
    share. A log that is not an IonLog records nothing.
    """
    log_and_print(flog, strout)
    if isinstance(flog, IonLog):
        flog.add_detail(tables, kind, strout)


# NFKD keeps the letter of an accented character. It has no ASCII form for these characters, so
# each one gets its own replacement. A reference can hold a dash in a range of elements or pages.
ascii_replacements = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # hyphen with no break
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
        "\u00d7": "x",  # multiplication sign
        "\u00b0": " deg",  # degree sign
        "\u00b5": "u",  # micro sign
        "\u03bc": "u",  # Greek letter mu
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2192": "->",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00df": "ss",
        "\u00f8": "o",
        "\u00d8": "O",
        "\u00e6": "ae",
        "\u00c6": "AE",
        "\u0142": "l",
        "\u0141": "L",
    }
)


def to_ascii(text: str) -> str:
    """Give the text in ASCII characters only, for a comment line of an output file.

    A program that opens an output file with the encoding of an ASCII locale stops on the first
    other character, and an author name such as Flörs has one. NFKD (the Unicode compatibility
    decomposition) splits an accent from its letter, so the letter stays. A character with no
    ASCII form becomes a question mark. It must not go away, because the text on its two sides
    would then join, for example the two elements of a range.
    """
    decomposed = unicodedata.normalize("NFKD", text.translate(ascii_replacements))
    return "".join(
        character if character.isascii() else "?" for character in decomposed if not unicodedata.combining(character)
    )


def count_text(count: int, noun: str, plural: str | None = None) -> str:
    """Give a count with its noun, for example "1 transition" or "3 transitions"."""
    return f"{count:d} {noun}" if count == 1 else f"{count:d} {plural or noun + 's'}"


def comment_lines(lines: Iterable[str]) -> Iterator[str]:
    """Turn text lines into the comment lines of an ARTIS input file, in ASCII, each with its line end.

    ARTIS takes a line as a comment only when its first character that is not a space is a #.
    A text line can hold a line break, so each part gets its own #.

    The three writers of output.py and the writer of chargetransfer.txt use this function, and a
    checksum test covers each of those files. A change here can therefore change all of them.
    """
    for line in lines:
        for part in to_ascii(line).splitlines() or [""]:
            yield f"# {part}".rstrip() + "\n"


def without_compression_extension(filename: str) -> str:
    """Remove the extension of a compression (.zst, .gz or .xz) from a file name, for a comment line.

    A reader accepts a data file with or without such an extension. The output files must be the
    same for the two forms, so a comment line names the file with no such extension.
    """
    for extension in compression_extensions:
        if extension and filename.endswith(extension):
            return filename.removesuffix(extension)
    return filename


@contextmanager
def open_for_atomic_write(path: Path) -> Generator[t.TextIO]:
    """Open a new temporary file beside path. At the end of the block, replace path with it.

    A failure in the block, for example of a reader or of a full disk, keeps the earlier file and
    removes the temporary file. A failure of the replace, for example when path is a folder,
    removes it also. The replace of a file in the same folder is atomic. Each call has its own
    temporary file, so two runs into one folder do not write into the same file.
    """
    temppath = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temppath.open(mode="x", encoding="utf-8") as fout:
            yield fout
        temppath.replace(path)
    except BaseException:
        temppath.unlink(missing_ok=True)
        raise


def path_in_data_folder(filepath: str | Path, datafolder: Path) -> str:
    """Render the path of a file in a data folder of the repository, for a comment line.

    datafolder is the path of the data folder before resolve(), for example
    PYDIR / ".." / "atomic-data-adas". The result starts with the name of that folder in the
    repository. A data folder can be a symbolic link to a different disk. The name of the link
    target depends on the machine, so it must not go into an output file. The result has no
    extension of a compression (see without_compression_extension()).
    """
    filepath = without_compression_extension(str(filepath))
    resolvedfolder = datafolder.resolve()
    # the lexical form first and then the form with each link followed, as path_for_log() does
    for normalise in (os.path.abspath, os.path.realpath):
        try:
            # as_posix(): the same separator on each system, so the output files do not depend on it
            return f"{datafolder.name}/{Path(normalise(filepath)).relative_to(normalise(resolvedfolder)).as_posix()}"
        except ValueError:
            continue
    # a file outside the data folder keeps its own path
    return path_for_log(filepath)


# The date is from the provenance lines of artisatomic/nist_ionization.txt.zst. The export does
# not record the version of the database.
nist_ionization_energy_comment = (
    "The ionisation energy does not come from the data set of the levels. It comes from the NIST Atomic Spectra"
    " Database, https://physics.nist.gov/asd, doi:10.18434/T4W30F (a table that artisatomic got on 2022-11-23)."
)


def nist_ionization_energy_ev(atomic_number: int, ion_stage: int, flog) -> float:
    """Give the NIST ionisation energy of an ion in eV, and record in adata.txt that it comes from NIST."""
    ionization_energy_ev = get_nist_ionization_energies_ev()[atomic_number, ion_stage]
    log_comment(flog, ("adata",), nist_ionization_energy_comment)
    log_and_print(flog, f"The NIST table gives an ionisation energy of {ionization_energy_ev} eV.")
    return ionization_energy_ev


def path_for_log(filepath: str | Path, relative_to: Path | None = None) -> str:
    """Render an input data path for a log file, relative to a directory.

    The log file must not depend on the location of the repository checkout, so an absolute
    path would be wrong there. The default directory is the repository root. A reader whose files
    all sit under one data folder passes that folder, which keeps the logged path short.

    The function compares the two paths lexically first, and with every symbolic link followed
    second. A data folder is often a symbolic link to another disk, and only the lexical form
    keeps such a path short. The two forms of a path are the same where no link is involved.

    The function falls back to the repository root, and then to the path itself. Some readers load
    data from outside the repository, and such a path comes back unchanged.
    """

    def lexical(path: str | Path) -> Path:
        # abspath removes a ".." without a look at the disk. Path.resolve(), which the ruff rule
        # asks for, follows every symbolic link, and this function must not do that here
        return Path(os.path.abspath(path))  # ruff: ignore[os-path-abspath]

    def followlinks(path: str | Path) -> Path:
        return Path(path).resolve()

    bases = [PYDIR.parent] if relative_to is None else [relative_to, PYDIR.parent]
    for normalise in (lexical, followlinks):
        for base in bases:
            try:
                # as_posix(): the same separator on each system, so the output files do not depend on it
                return normalise(filepath).relative_to(normalise(base)).as_posix()
            except ValueError:
                continue

    return Path(filepath).as_posix()


fortran_exponent_without_letter_regex = re.compile(r"([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+))([+-][0-9]+)")


def fortran_float(text: str) -> float:
    """Convert a number that a Fortran program wrote, where the exponent letter can be D or absent.

    Fortran input reads 6.01-04 as 6.01E-04, and SIL/XI/19apr23/col_data of CMFGEN gives that form.
    The function tries that form only for a text that float() rejects.
    """
    try:
        return float(text.replace("D", "E"))
    except ValueError:
        match = fortran_exponent_without_letter_regex.fullmatch(text)
        if match is None:
            raise
        return float(f"{match[1]}E{match[2]}")


def isfloat(value: t.Any) -> bool:
    """Whether a string parses as a float, with Fortran's D exponent (1.5D-3) permitted.

    The CMFGEN oscillator reader calls this once for each field of each level line (about 186000
    times for the cmfgen test set). The function calls replace() only when the field contains a D,
    which avoids a copy of every field.
    """
    try:
        float(value.replace("D", "E") if "D" in value else value)
    except ValueError:
        return False

    return True


def split_levels_above_ionization(
    dflevels: pl.DataFrame,
    energycolumn: str,
    indexcolumn: str,
    ionization_energy_in_ev: float,
    atomic_number: int,
    ion_stage: int,
    flog: t.Any,
) -> tuple[pl.DataFrame, set[int]]:
    """Split a level table into the bound levels and the file indices of the levels above the ionisation energy.

    A level above the ionisation energy is not a bound level of the ion, so the reader drops it.
    The function also returns the file index of every dropped level. With those indices, the
    reader knows whether a transition names a dropped level or an unknown level.

    The function stops the run when no bound level is left. Such an ion would go to the output
    with no level.

    The callers reject a level with no energy before they call this function. fill_null(False) is
    a safety net, because a null compares as null and would leave the level in both results.
    """
    above_ionization = (pl.col(energycolumn) > (ionization_energy_in_ev / hc_in_ev_cm)).fill_null(False)
    fileindices_above_ionization = {int(fileindex) for fileindex in dflevels.filter(above_ionization)[indexcolumn]}
    if fileindices_above_ionization:
        log_comment(
            flog,
            ("adata",),
            f"WARNING: The reader dropped {count_text(len(fileindices_above_ionization), 'level')} above the"
            " ionisation energy.",
        )

    dfboundlevels = dflevels.filter(~above_ionization)

    # not an assert: an ion with no bound level would go to the output as an empty ion
    if dfboundlevels.is_empty():
        msg = (
            f"Every one of the {dflevels.height} levels of Z={atomic_number} ion_stage {ion_stage} is above the"
            f" ionisation energy of {ionization_energy_in_ev} eV."
        )
        raise ValueError(msg)

    return dfboundlevels, fileindices_above_ionization


def check_no_nulls(table: pl.DataFrame, sourcename: str) -> pl.DataFrame:
    """Stop the run if a column of a parsed table holds a null.

    A null means that the field was blank, or that a line stopped before the end of the column.
    Every column that a reader cuts must have a value in every row. A null that passes here
    reaches int() or the output writer, which report neither the file nor the column.
    """
    # not an assert: a truncated data file must stop the run, and must name the column
    nullcounts = {name: count for name, count in table.null_count().row(0, named=True).items() if count > 0}
    if nullcounts:
        msg = f"{sourcename} has rows with no value: {nullcounts}. A field is blank, or a line is too short."
        raise ValueError(msg)

    return table


def check_row_count(
    table: pl.DataFrame, headerlines: Iterable[str], key: str, separator: str, sourcename: str
) -> pl.DataFrame:
    """Stop the run if the count of rows in the table differs from the count that the header of the file declares.

    FAC writes "NLEV = N" in a level file and "NTRANS = N" in a transition file. The Lisbon files
    write "Number Levels: N" and "Number Transitions: N". A copy of a shared-drive file can stop
    between two rows. The short file then parses without an error, and the ion goes to the output
    with a part of its levels or its transitions.
    """
    # not an assert: a partial data file must stop the run, and the check must survive python -O
    pattern = re.compile(rf"\s*{re.escape(key)}\s*{re.escape(separator)}\s*(\d+)")
    rowcounts = [int(match[1]) for line in headerlines if (match := pattern.match(line))]
    if not rowcounts:
        msg = f"{sourcename} has no {key} line in its header. The file is incomplete."
        raise ValueError(msg)

    if table.height != rowcounts[0]:
        cause = "is incomplete" if table.height < rowcounts[0] else "has too many rows"
        msg = f"{sourcename} declares {key} = {rowcounts[0]} but holds {table.height} rows. The file {cause}."
        raise ValueError(msg)

    return table


def drop_transitions_of_levels(
    dflines: pl.DataFrame,
    lowercolumn: str,
    uppercolumn: str,
    fileindices_dropped: set[int],
    sourcename: str,
    flog: t.Any,
) -> pl.DataFrame:
    """Drop the transitions that name a level above the ionisation energy.

    split_levels_above_ionization() gives the file index of every dropped level. Such a level has
    no level id, so every transition that names it goes with it.

    A null file index stops the run. is_in() gives null for a null index, so the filter would drop
    the row and count it with the transitions above the ionisation energy.
    """
    check_no_nulls(dflines.select(lowercolumn, uppercolumn), sourcename)
    # is_in() of a set of int raises for a column of floats, with a message that names no file
    check_integer_columns(dflines, (lowercolumn, uppercolumn), sourcename)

    names_a_dropped_level = pl.col(lowercolumn).is_in(fileindices_dropped) | pl.col(uppercolumn).is_in(
        fileindices_dropped
    )
    # fill_null(False) is a safety net: the check above rejects a null file index first
    dfkeptlines = dflines.filter(~names_a_dropped_level.fill_null(False))

    skipped_count = dflines.height - dfkeptlines.height
    if dfkeptlines.is_empty() and skipped_count > 0:
        # the writer accepts an ion with no transition, and 66DyIII_calib is such an ion
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: The reader skipped all {skipped_count:d} transitions, because each one names a level above the"
            " ionisation energy. The ion has no transitions in the output.",
        )
    elif skipped_count > 0:
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: The reader skipped {skipped_count:d} transitions that name a level above the ionisation energy.",
        )

    return dfkeptlines


compression_extensions = ("", ".zst", ".gz", ".xz")


def ion_filename_pattern(suffix: str) -> re.Pattern[str]:
    """Build the pattern of a data file that a reader names "<atomic number>_<ion stage><suffix>".

    The pattern also accepts every compressed form of the name, e.g. "26_2.txt.zst".
    """
    extensions = "|".join(re.escape(ext) for ext in compression_extensions)
    return re.compile(rf"^(\d+)_(\d+){re.escape(suffix)}({extensions})$")


def ions_from_filenames(filepaths: Iterable[Path], pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Return the atomic number and the ion stage of each file name that the pattern matches.

    A glob also finds a file that a sync client copied, e.g. "26_1 2.txt". This function prints a
    warning for such a name and skips the file. int() on the parts of that name stops the whole
    ion selection instead, with a message that names no file.
    """
    ions = set()
    for filepath in filepaths:
        match = pattern.match(filepath.name)
        if match is None:
            print(f"WARNING: The file name {filepath.name} is not <atomic number>_<ion stage>. The reader skips it.")
            continue
        ions.add((int(match[1]), int(match[2])))

    return sorted(ions)


def find_file_check_extension(filename: str | Path) -> Path | None:
    """Find a data file by its plain name, accepting any of the compressed variants of that name.

    Returns None if neither the plain name nor any compressed form exists. A caller that treats
    a missing file as "no data for this ion" can then say so and does not open the file.
    """
    return next((path for ext in compression_extensions if (path := Path(f"{filename}{ext}")).is_file()), None)


def find_file_check_extension_or_raise(filename: str | Path) -> Path:
    """Find a data file by its plain name, and raise if no form of the name exists."""
    filepath = find_file_check_extension(filename)
    if filepath is None:
        filepaths = [f"{filename}{ext}" for ext in compression_extensions]
        msg = f"Could not find any of the following files:\n  {'\n  '.join(filepaths)}."
        raise FileNotFoundError(msg)

    return filepath


def file_sha256(path: Path) -> str:
    """Give the SHA-256 hash of the content of a file.

    The function has no cache. A change to the content can keep the size and the time of the last
    change, so a cache with those keys could give an old hash.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def converted_parquet_path(parquetpath: Path, hdf5path: Path) -> Path:
    """Give the path of a Parquet file that artisatomic/hdf5_to_parquet.py made from an HDF5 file.

    The function stops the run if the Parquet file does not exist. The script records the SHA-256
    hash of the HDF5 file in the metadata of each Parquet file. If the HDF5 file is present and has a
    different hash, the user changed it and did not convert it again. The function then stops the
    run, because the Parquet file holds the old data.
    """
    if not parquetpath.exists():
        msg = f"{parquetpath} does not exist. Make it from {hdf5path} with artisatomic/hdf5_to_parquet.py."
        raise FileNotFoundError(msg)
    if hdf5path.exists():
        recordedhash = pl.read_parquet_metadata(parquetpath).get("hdf5_file_sha256")
        if recordedhash != file_sha256(hdf5path):
            msg = (
                f"{parquetpath} does not come from the current {hdf5path}."
                f" Convert {hdf5path.name} again with artisatomic/hdf5_to_parquet.py."
            )
            raise ValueError(msg)
    return parquetpath


def xopen_check_extension(filename: str | Path, **kwargs: t.Any) -> t.IO[t.Any]:
    """Open a data file, or a compressed variant of the name if the plain file does not exist.

    The data sets ship some files compressed and some not, and the set of compressed files varies
    between downloads. Callers name the plain file, and this function finds the form that is
    present.

    The default threads=0 decompresses in this process. With threads above 0, xopen starts a process
    that writes into a pipe. A reader that closes the file before its end, for example after the
    header lines, then makes that thread of xopen print a BrokenPipeError.
    """
    from xopen import xopen

    kwargs.setdefault("threads", 0)
    return xopen(find_file_check_extension_or_raise(filename), **kwargs)


# the command of each compression format that reads a file and writes the plain data to its output
decompress_commands = {".zst": "zstd -dc", ".gz": "gzip -dc", ".xz": "xz -dc"}
# the command of each compression format that reads plain data and writes the compressed data to its output
compress_commands = {".zst": "zstd -c", ".gz": "gzip -c", ".xz": "xz -c"}


def utf8_conversion_command(filepath: Path) -> str:
    """Give a shell command that converts a data file from iso-8859-1 to utf-8 and keeps its compression.

    iconv on a compressed file would convert the bytes of the archive, and the result is not an
    archive. The command therefore decompresses the file, converts the text, and compresses it
    again. It writes a new file beside the data file. It replaces the data file only if each
    step succeeds (pipefail), so a failure leaves the data file as it was.

    dash, csh and tcsh have no pipefail option. The command for a compressed file therefore
    starts bash, so the user can paste it into each shell.
    """
    source = shlex.quote(str(filepath))
    temporary = shlex.quote(f"{filepath}.utf8.tmp")
    extension = next((ext for ext in compression_extensions if ext and filepath.name.endswith(ext)), "")
    if not extension:
        return f"iconv -f iso-8859-1 -t utf-8 {source} > {temporary} && mv {temporary} {source}"
    pipeline = (
        f"set -o pipefail; {decompress_commands[extension]} {source} | iconv -f iso-8859-1 -t utf-8"
        f" | {compress_commands[extension]} > {temporary} && mv {temporary} {source}"
    )
    return f"bash -c {shlex.quote(pipeline)}"


def rewrite_file_as_utf8(filename: str | Path) -> bool:
    """Rewrite a data file as utf-8 if it is not utf-8, and return True if it did so.

    CMFGEN writes an author's name with an accent, which leaves a few of its files in
    iso-8859-1. Neither Python nor polars reads such a file, so a reader that meets one
    converts it once, in place, and reads it again.
    """
    from xopen import xopen

    filepath = find_file_check_extension_or_raise(filename)
    with xopen(filepath, "rb") as fin:
        filebytes = fin.read()

    try:
        filebytes.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        return False

    print(f"{filepath} is not utf-8. artisatomic rewrites the file as utf-8 from iso-8859-1.")
    # every byte is a character in iso-8859-1, so this decode cannot fail
    text = filebytes.decode("iso-8859-1")
    # A temporary file beside the data file, and then a replace, so that an interrupt cannot leave a
    # part of the data file. The temporary name keeps the compression extension, because xopen
    # selects the compression from it.
    extension = next((ext for ext in compression_extensions if ext and filepath.name.endswith(ext)), "")
    temppath = filepath.with_name(f"{filepath.name.removesuffix(extension)}.{secrets.token_hex(8)}.tmp{extension}")
    try:
        with xopen(temppath, "wt", encoding="utf-8") as fout:
            fout.write(text)
        temppath.replace(filepath)
    except OSError as exc:
        temppath.unlink(missing_ok=True)
        msg = (
            f"Could not rewrite {filepath} as utf-8: {exc}\n"
            f"Convert the file by hand. Then run this again:\n"
            f"  {utf8_conversion_command(filepath)}"
        )
        raise RuntimeError(msg) from exc
    except BaseException:
        temppath.unlink(missing_ok=True)
        raise

    return True


def fixed_width_column(offset: int, width: int | None = None) -> pl.Expr:
    """Return an expression for the fixed columns of the "line" column, with no whitespace at the ends.

    With no width, the columns go to the end of the line. A blank field, and a line too short to
    reach the field, both give "". A cast with strict=False, or null_if_blank(), makes that a null.
    """
    return pl.col("line").str.slice(offset, width).str.strip_chars()


def null_if_blank(text: pl.Expr) -> pl.Expr:
    """Return the text, with a null in place of an empty text.

    This is faster than replace("", None), which maps each value through a general table.
    """
    return pl.when(text.ne("")).then(text)


def scan_file_lines(filename: str | Path, skip_lines: int = 0) -> pl.LazyFrame:
    """Read a text file into a lazy frame that holds one line in each row of a "line" column.

    polars cuts the columns out of every line at once, with str.slice() or str.extract_all().
    That is much faster than a fixed-width parser that reads one line at a time in Python.

    The caller names the plain file, as for xopen_check_extension(). polars reads a plain, a
    gzip, or a zstd file itself. It cannot read the xz form, which xopen decompresses into
    memory instead. The scan of those bytes is lazy also, so a file with no line gives its
    NoDataError at collect() for each form.
    """
    filepath = find_file_check_extension_or_raise(filename)

    csv_options: dict[str, t.Any] = {
        # a separator that the data files cannot contain keeps each whole line in one column
        "separator": "\x1f",
        "has_header": False,
        "new_columns": ["line"],
        "quote_char": None,
        "infer_schema_length": 0,
        "skip_lines": skip_lines,
    }

    if filepath.suffix == ".xz":
        from xopen import xopen

        with xopen(filepath, "rb") as fin:
            return pl.scan_csv(io.BytesIO(fin.read()), **csv_options)

    return pl.scan_csv(filepath, **csv_options)


NIST_IONIZATION_PATH = PYDIR / "nist_ionization.txt.zst"


def parse_nist_ionization_table(text: str) -> tuple[list[str], dict[tuple[int, int], float]]:
    """Parse the tab-separated NIST table of ionisation energies.

    The result holds the provenance lines at the top of the table (the lines that start with "#")
    and the energies, keyed by (atomic_number, ion_stage). The footnotes of the table follow the
    data rows, after a line that starts with "Notes:". A blank energy means that NIST lists none,
    so the ion gets no entry. Any other row that does not parse raises a ValueError.
    """
    lines = text.splitlines()
    provenance = [line.removeprefix("#").strip() for line in lines if line.startswith("#")]
    datalines = [line for line in lines if not line.startswith("#")]
    for index, line in enumerate(datalines):
        if line.startswith("Notes:"):
            datalines = datalines[:index]
            break

    dfnist = pl.read_csv(
        io.StringIO("\n".join(datalines)),
        separator="\t",
        columns=["At. num", "Ion Charge", "Ionization Energy (a) (eV)"],
        infer_schema=False,
    ).fill_null("")
    energies = {}
    for atomic_number, ion_charge, ioniz_ev in dfnist.iter_rows():
        if not ioniz_ev:
            continue  # a blank energy means that NIST lists none
        try:
            key = (int(atomic_number), int(ion_charge) + 1)
            energy_ev = float(ioniz_ev)
        except ValueError as err:
            msg = f"The NIST table has a row that does not parse: {atomic_number!r} {ion_charge!r} {ioniz_ev!r}"
            raise ValueError(msg) from err
        if not math.isfinite(energy_ev):
            msg = f"The NIST table has a non-finite energy for Z={atomic_number} charge {ion_charge}"
            raise ValueError(msg)
        energies[key] = energy_ev
    return provenance, energies


@lru_cache(maxsize=1)
def _read_nist_ionization_table() -> tuple[list[str], dict[tuple[int, int], float]]:
    """Read the NIST table that the package ships, artisatomic/nist_ionization.txt.zst."""
    from xopen import xopen

    with xopen(NIST_IONIZATION_PATH, encoding="utf-8") as fnist:
        return parse_nist_ionization_table(fnist.read())


def get_nist_ionization_energies_ev() -> dict[tuple[int, int], float]:
    """Get a dictionary where dictioniz[(atomic_number, ion_stage)] = ionization_energy_ev."""
    return _read_nist_ionization_table()[1]


@lru_cache(maxsize=1)
def get_process_pool() -> ProcessPoolExecutor:
    """Get the one process pool for the whole run, and create it on the first use.

    A new pool costs about 0.6 s however small the batch, because "spawn" makes every worker
    re-import this package and its numpy and polars dependencies. A build calls parallel_map()
    for each ion and for each photoionisation file. A new pool for each call would spend most of
    its time in startup. The peak memory does not change (the same workers, alive for longer).
    """
    # an explicit spawn context rather than mp.set_start_method(force=True), which reached
    # outside this function to change the default for the whole process
    pool = ProcessPoolExecutor(mp_context=mp.get_context("spawn"))
    atexit.register(pool.shutdown, wait=False, cancel_futures=True)
    return pool


def parallel_map[ResultType](
    fn: Callable[..., ResultType],
    *iterables: Iterable[t.Any],
    chunksize: int | None = None,
) -> list[ResultType]:
    """Execute a parallel map, with threads on a free-threading python and processes otherwise.

    Every iterable must have the same length. Executor.map() stops at the shortest iterable, as
    zip() does. A short iterable would therefore drop the tail of the work without an error, and
    the three paths below would not drop the same items.

    The signature accepts no other keywords. A call cannot give its own pool settings, such as
    max_workers, because the processes come from the run-wide pool of get_process_pool().
    """
    # use a thread pool if we have no GIL (free threading)
    use_multiprocessing = sys._is_gil_enabled()  # ruff: ignore[private-member-access]

    # Materialise the iterables to measure the work. The chunk size and the serial cutoff below
    # both need a length, and the callers pass views and generators.
    lists = [list(iterable) for iterable in iterables]
    lengths = [len(x) for x in lists]
    # not an assert: this check decides how much of the work runs, so it must survive python -O
    if len(set(lengths)) > 1:
        msg = f"parallel_map() received iterables of different lengths: {lengths}"
        raise ValueError(msg)
    nitems = lengths[0] if lengths else 0

    # Even with the pool already up, a handful of items costs more in IPC than the work itself.
    # This path does them here (readadasdata reduces four cross section tables at a time).
    if nitems <= 32:
        return list(itertools.starmap(fn, zip(*lists, strict=True)))

    if use_multiprocessing:
        if chunksize is None:
            # Without a chunk size, items go to the workers one at a time, and the IPC for each item
            # costs more than the work.
            chunksize = max(1, nitems // ((os.process_cpu_count() or 1) * 4))
        return list(get_process_pool().map(fn, *lists, chunksize=chunksize))

    # ThreadPoolExecutor.map() ignores a chunk size
    with ThreadPoolExecutor() as executor:
        return list(executor.map(fn, *lists))


def map_chunks[ItemType, ResultType](
    fn: Callable[[ItemType], ResultType], chunks: list[ItemType]
) -> Iterator[ResultType]:
    """Map fn over a few large chunks of work in the run-wide pool, and give the results in order.

    parallel_map() does a list of 32 items or fewer in this process, because a small item costs
    more in IPC than in work. A chunk here is large, so each chunk goes to the pool. The results
    come one at a time, so a caller can write each result and release it before the next one.
    """
    if not sys._is_gil_enabled():  # ruff: ignore[private-member-access]
        with ThreadPoolExecutor() as executor:
            yield from executor.map(fn, chunks)
        return
    yield from get_process_pool().map(fn, chunks)


def drop_handlers(list_ions: list[tuple[int, str]]) -> list[int]:
    """Replace [(ion_stage1, 'handler1'), (ion_stage2, 'handler2')] with [ion_stage1, ion_stage2]."""
    return [ion_stage for ion_stage, _handler in list_ions]


def check_ion_stages_contiguous(ion_handlers: list[tuple[int, list[tuple[int, str]]]]) -> None:
    """Reject an element that has a gap in its ion stages.

    compositiondata.txt gives the lowest and the highest ion stage of an element, and no list. A
    gap would therefore claim ions that the run never wrote. Not an assert: this guards written
    output and must survive python -O.
    """
    for atomic_number, listions in ion_handlers:
        ion_stages = drop_handlers(listions)
        if not ion_stages:
            continue
        ion_stage_min = min(ion_stages)
        ion_stage_max = max(ion_stages)
        missing = [ion_stage for ion_stage in range(ion_stage_min, ion_stage_max + 1) if ion_stage not in ion_stages]
        if missing:
            msg = f"Missing ion stages {missing} for Z={atomic_number} between {ion_stage_min} and {ion_stage_max}"
            raise ValueError(msg)


def sort_ion_handlers(
    ion_handlers: list[tuple[int, list[tuple[int, str]]]],
) -> list[tuple[int, list[tuple[int, str]]]]:
    """Sort by atomic number, and each element's ions by ion stage.

    process_files() relies on the ion stages in order from lowest to highest to identify the top
    ion and to find each ion's photoionisation target. This function normalises the order before
    write_files() in cli.py writes the handler list to artisatomicionhandlers_used.json and passes it
    to write_compositionfile().

    This function rejects a duplicated element or ion stage, because the code downstream trusts
    the list. The ion count of write_compositionfile() is max - min + 1, so it cannot see a
    duplicate. A duplicate would therefore make compositiondata.txt disagree with the other output
    files.
    """
    atomic_numbers = [atomic_number for atomic_number, _listions in ion_handlers]
    if len(set(atomic_numbers)) != len(atomic_numbers):
        duplicates = sorted({z for z in atomic_numbers if atomic_numbers.count(z) > 1})
        msg = f"The ion handlers list contains more than one entry for Z={duplicates}."
        raise ValueError(msg)
    for atomic_number, listions in ion_handlers:
        ion_stages = [ion_stage for ion_stage, _handler in listions]
        if len(set(ion_stages)) != len(ion_stages):
            duplicates = sorted({s for s in ion_stages if ion_stages.count(s) > 1})
            msg = f"The ion handlers list contains ion stage {duplicates} more than once for Z={atomic_number}."
            raise ValueError(msg)

    return sorted(
        ((atomic_number, sorted(listions, key=operator.itemgetter(0))) for atomic_number, listions in ion_handlers),
        key=operator.itemgetter(0),
    )


def add_handlers_if_not_set(
    ion_handlers: list[tuple[int, list[tuple[int, str]]]],
    ions: Iterable[tuple[int | str, int | str]],
    handler: str,
) -> list[tuple[int, list[tuple[int, str]]]]:
    """Return a new sorted ion_handlers list with the handler added to each (atomic_number, ion_stage) of ions.

    An ion that the list already holds keeps the handler that it has. The function does not modify
    the input list, so the caller must use the return value.
    """
    ion_handlers_out: list[tuple[int, list[tuple[int, str]]]] = [
        (atomic_number, list(list_ions_handlers)) for atomic_number, list_ions_handlers in ion_handlers
    ]
    # a duplicated element keeps only its last entry here, and sort_ion_handlers() rejects the list
    list_ions_of_element = dict(ion_handlers_out)

    for ion in ions:
        # Readers derive these from numpy data, and json.dump() in write_files() cannot serialise numpy
        # integers. Normalise them here and not in each caller.
        atomic_number = int(ion[0])
        ion_stage = int(ion[1])

        list_ions_handlers_out = list_ions_of_element.get(atomic_number)
        if list_ions_handlers_out is None:
            list_ions_handlers_out = []
            list_ions_of_element[atomic_number] = list_ions_handlers_out
            ion_handlers_out.append((atomic_number, list_ions_handlers_out))

        if ion_stage not in drop_handlers(list_ions_handlers_out):
            list_ions_handlers_out.append((ion_stage, handler))

    return sort_ion_handlers(ion_handlers_out)
