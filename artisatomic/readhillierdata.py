"""Read levels, transitions, collision strengths and cross sections from Hillier's CMFGEN data."""

import contextlib
import io
import math
import os
import re
import typing as t
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from functools import cache
from functools import lru_cache
from functools import reduce
from pathlib import Path
from string import ascii_uppercase

import numpy as np
import numpy.typing as npt
import polars as pl

from artisatomic.base import add_handlers_if_not_set
from artisatomic.base import count_text
from artisatomic.base import elsymbols
from artisatomic.base import find_file_check_extension
from artisatomic.base import fortran_float
from artisatomic.base import get_nist_ionization_energies_ev
from artisatomic.base import h_in_ev_seconds
from artisatomic.base import hc_in_ev_angstrom
from artisatomic.base import hc_in_ev_cm
from artisatomic.base import ion_label
from artisatomic.base import IonLog
from artisatomic.base import isfloat
from artisatomic.base import log_and_print
from artisatomic.base import log_comment
from artisatomic.base import log_detail
from artisatomic.base import log_source
from artisatomic.base import nist_ionization_energy_comment
from artisatomic.base import output_xgrid
from artisatomic.base import path_in_data_folder
from artisatomic.base import phixs_nu_cubed_tail
from artisatomic.base import PhixsData
from artisatomic.base import PYDIR
from artisatomic.base import rewrite_file_as_utf8
from artisatomic.base import roman_numerals
from artisatomic.base import ryd_to_ev
from artisatomic.base import scan_file_lines
from artisatomic.base import upsilon_frame
from artisatomic.base import upsilon_schema
from artisatomic.base import xopen_check_extension
from artisatomic.levelnames import get_config_parity
from artisatomic.levelnames import has_merge_marker_letter
from artisatomic.levelnames import has_merged_orbital
from artisatomic.levelnames import lchars
from artisatomic.levelnames import lchars_lower
from artisatomic.levelnames import subshell_capacity

# Column layout of the level table in the oldest oscillator files, which carry no header line
# (no "!Format date"). Its fourth column is a threshold FREQUENCY, not an energy.
hillier_rowformat_noheader = "levelname g energyabovegsinpercm freqtentothe15hz lambdaangstrom hillierlevelid"


# The files disagree on which columns they carry. The frame keeps only these columns, so every
# ion gets the same frame. Neither parity nor J is in the file. The reader takes both from the
# level name, and both decide whether a transition is forbidden.
class HillierEnergyLevel(t.NamedTuple):
    """One energy level read from a CMFGEN oscillator file."""

    levelname: str
    g: float
    energyabovegsinpercm: float
    lambdaangstrom: float
    hillierlevelid: int
    parity: int | None  # None where the level has no definite parity, e.g. a merged '1___'
    j: float | None  # None where the name carries no J, as a term-resolved level does not


class HillierTransition(t.NamedTuple):
    """One bound-bound transition read from a CMFGEN oscillator file, keyed by level name."""

    namefrom: str
    nameto: str
    f: float
    A: float
    i: int
    j: int
    hilliertransitionid: int


# every polars column is nullable, so an optional field needs no separate dtype
_pl_dtype_of = {
    str: pl.String,
    float: pl.Float64,
    int: pl.Int64,
    int | None: pl.Int64,
    float | None: pl.Float64,
}

# derived from the NamedTuples so the row classes stay the single source of the frame layouts
hillier_level_schema = pl.Schema(
    {name: _pl_dtype_of[fieldtype] for name, fieldtype in HillierEnergyLevel.__annotations__.items()}
)
hillier_transition_schema = pl.Schema(
    {name: _pl_dtype_of[fieldtype] for name, fieldtype in HillierTransition.__annotations__.items()}
)

# every schema column except the two that come from the level name is a column of the table
hillier_required_filecolumns = tuple(colname for colname in hillier_level_schema if colname not in {"parity", "j"})


class IonFiles(t.NamedTuple):
    """The CMFGEN files holding one ion's levels, cross sections and collision data."""

    folder: str
    levelstransitionsfilename: str
    photfilenames: tuple[str, ...]
    coldatafilename: str


def phot_data_names(count: int) -> tuple[str, ...]:
    """Get the standard CMFGEN photoionisation file names for one ion."""
    return tuple(f"phot_data_{ascii_uppercase[index]}" for index in range(count))


default_ion_files = IonFiles("19apr23", "osc_data", phot_data_names(1), "col_data")

default_ion_stages: dict[int, Iterable[int]] = {
    6: range(1, 7),  # C
    7: range(5, 8),  # N
    8: (2, 3, 5, 6, 7, 8),  # O
    10: range(1, 9),  # Ne
    11: range(1, 10),  # Na
    12: range(1, 11),  # Mg
    13: range(1, 12),  # Al
    14: (1, *range(3, 13)),  # Si
    15: range(2, 12),  # P (I not in CMFGEN)
    16: range(1, 11),  # S
    17: range(4, 8),  # Cl (only ions IV to VII)
    18: range(1, 11),  # Ar
    19: range(1, 12),  # K
    20: range(1, 12),  # Ca
    21: range(1, 4),  # Sc (only I-III are in CMFGEN)
    22: range(2, 4),  # Ti (no Ti IV, see ions_data below)
    24: range(1, 15),  # Cr
    25: range(2, 8),  # Mn (Mn I is not in CMFGEN)
    26: (2, 3, *range(5, 17)),  # Fe
    27: range(1, 10),  # Co
    28: range(1, 17),  # Ni
}

ions_data = {
    (atomic_number, ion_stage): default_ion_files
    for atomic_number, ion_stages in default_ion_stages.items()
    for ion_stage in ion_stages
}

# keys are (atomic number, ion stage)
ions_data |= {
    # H
    (1, 1): IonFiles("5dec96", "hi_osc.dat", ("hiphot.dat",), "hicol.dat"),
    (1, 2): IonFiles("", "", (), ""),
    # He
    (2, 1): IonFiles("11may07", "heioscdat_a7.dat_old", ("heiphot_a7.dat",), "heicol.dat"),
    (2, 2): IonFiles("5dec96", "he2_osc.dat", ("he2phot.dat",), "he2col.dat"),
    (2, 3): IonFiles("", "", (), ""),
    # C
    (6, 2): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    (6, 3): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    # N
    (7, 1): IonFiles("19apr23", "osc_data", phot_data_names(4), "col_data"),
    (7, 2): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    (7, 3): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    (7, 4): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    # O
    (8, 1): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    (8, 4): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    # F
    (9, 2): IonFiles("tst", "fin_osc", ("phot_data_a", "phot_data_b", "phot_data_c"), ""),
    (9, 3): IonFiles("tst", "fin_osc", ("phot_data_a", "phot_data_b", "phot_data_c", "phot_data_d"), ""),
    # Si
    (14, 2): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    # P
    (15, 4): IonFiles("19apr23", "osc_data", phot_data_names(2), "col_data"),
    # Ti IV: the 19apr23 files hold 126 levels and 1000 transitions, but the collision file is a
    # header only. The 18oct00 file tkiv_osc.dat declares the same 126 levels. Not included.
    # (22, 4): IonFiles("19apr23", "osc_data", phot_data_names(1), "col_data"),
    # V (only V I is in CMFGEN and it has a single level)
    # (23, 1): IonFiles("27may10", "vi_osc", ("vi_phot",), "col_guess.dat"),
    # Fe
    # REV_PHOT_DATA names its levels with an older convention. It matches only 15 of the 567
    # distinct non-J names of osc_data, which is 45 of the 1578 levels. phot_data_A matches all
    # of them, as it does for the other Fe stages.
    (26, 1): IonFiles("19apr23", "osc_data", phot_data_names(1), "col_data"),
    (26, 4): IonFiles("19apr23", "feiv_osc_rev2", phot_data_names(1), "col_data"),
    # Cu, Zn and above are probably not in CMFGEN.
    # Ba
    # (56, 2): IonFiles("19apr23", "osc_data", phot_data_names(1), "col_data"),
}

elsymboltohilliercode = {
    "H": "HYD",
    "He": "HE",
    "C": "CARB",
    "N": "NIT",
    "O": "OXY",
    "F": "FLU",
    "Ne": "NEON",
    "Na": "NA",
    "Mg": "MG",
    "Al": "AL",
    "Si": "SIL",
    "P": "PHOS",
    "S": "SUL",
    "Cl": "CHL",
    "Ar": "ARG",
    "K": "POT",
    "Ca": "CA",
    "Sc": "SCAN",
    "Ti": "TIT",
    "V": "VAN",
    "Cr": "CHRO",
    "Mn": "MAN",
    "Fe": "FE",
    "Co": "COB",
    "Ni": "NICK",
    "Ba": "BAR",
}


atomic_number_to_hillier_code = {elsymbols.index(k): v for (k, v) in elsymboltohilliercode.items()}


class VY95PhixsFitRow(t.NamedTuple):
    """One analytic photoionisation cross section fit of Verner & Yakovlev (1995), A&AS, 109, 125-133."""

    n: int
    l: int
    E_th_eV: float
    E_0: float
    sigma_0: float
    y_a: float
    P: float
    y_w: float


# keys are (n, l), values are energy in Rydberg or cross_section in Megabarns.
# The values are arrays, because the reader calls get_hydrogenic_nl_phixstable() once per level per ion.
hyd_phixs_energygrid_ryd: dict[tuple[int, int], np.ndarray] = {}
hyd_phixs: dict[tuple[int, int], np.ndarray] = {}

# keys are n quantum number
hyd_gaunt_energygrid_ryd: dict[int, list[float]] = {}
hyd_gaunt_factor: dict[int, list[float]] = {}

# Maximum hydrogenic principal quantum number
max_hyd_l_n, max_hyd_gaunt_n = -1, -1


# the root of the CMFGEN data. The log file names each file relative to this folder
hillier_folder = PYDIR / ".." / "atomic-data-hillier"
hillier_datadir = hillier_folder.resolve()

# the "source:" line of the comment blocks in the output files (see Handler.description in iondata.py)
description = (
    "the CMFGEN atomic data compilation of Hillier. Hillier, D. J., Miller, D. L. (1998), ApJ, 496, 407-427,"
    " doi:10.1086/305350"
)

# The bare nuclei H II and He III have no oscillator file. read_levels_and_transitions() gives each
# one level from constants in the code.
bare_nuclei: frozenset[tuple[int, int]] = frozenset({(1, 2), (2, 3)})
bare_nucleus_description = (
    "constants of artisatomic, because no CMFGEN file gives a bare nucleus. The ion has one level with g = 1"
    " and no transition."
)


def description_of_ion(atomic_number: int, ion_stage: int) -> str:
    """Give the "source:" line of the levels and the transitions of one ion."""
    return bare_nucleus_description if (atomic_number, ion_stage) in bare_nuclei else description


def check_data_folder() -> None:
    """Stop the run if the CMFGEN data set is absent, with a message that names the download script."""
    datafolder = hillier_datadir / "atomic_21jun23"
    if not datafolder.is_dir():
        msg = (
            f"The CMFGEN data folder {datafolder} does not exist. To download the data set, run"
            f" '. ./setup_cmfgen_data.sh' in {hillier_datadir}."
        )
        raise FileNotFoundError(msg)


def hillier_ion_folder(atomic_number, ion_stage):
    """Directory of one ion's CMFGEN data, e.g. atomic_21jun23/FE/II for Fe II."""
    return str(
        hillier_datadir / "atomic_21jun23" / atomic_number_to_hillier_code[atomic_number] / roman_numerals[ion_stage]
    )


def get_level_parity(config: str) -> int:
    """Parity of a Hillier level name: 0 even, 1 odd, -1 no definite parity.

    A trailing 'e' or 'o' in the name is the parity, and almost every name has one. It is the only
    thing that reads the intermediate-coupling names correctly. In '3d5(4D)4po[3]' the term
    letter belongs to the parent term '(4D)' and not to the level. Some names have a wrong
    suffix, for example four 6h and 7h levels of Ar I. log_deltaj_contradictions() reports the
    strong lines that such a name makes forbidden.

    Names with no suffix fall back to the sum of l over the occupied orbitals. That leaves the
    levels that merge sub-levels of both parities and so have no parity to read:

    - CMFGEN's merged high-l levels ('2s2_13w_2W');
    - its merged n-levels ('1___', '13___', g = 2n^2);
    - He I's merged singlets and triplets ('8SNG', '8TRP').

    Those are -1. read_levels_and_transitions_from_file() stores them as null, and
    add_level_ids_forbidden() never counts a null as a parity match.
    """
    config = config.split("[", maxsplit=1)[0]
    if not config:
        return -1

    # A w or z merge marker spans both parities, whatever the suffix says. The test l >= n of
    # has_merged_orbital() comes after the suffix: it also finds names that state their parity
    # ('59947oo[11/2]' of Co I, the 5i and 6i levels of P VI).
    if has_merge_marker_letter(config):
        return -1

    if config[-1] == "e":
        return 0
    if config[-1] == "o":
        return 1

    if has_merged_orbital(config):
        return -1

    configparity = get_config_parity(config)
    return -1 if configparity is None else configparity


def get_level_j(levelname: str, g: float | None = None) -> float | None:
    """J of a Hillier level name, or None where the name does not state one.

    CMFGEN writes J in brackets at the end of a J-resolved level's name, as a whole number or a
    half-integer fraction: '3d6_a5De[4]', '3d5(4D)4po[9/2]'. A term-resolved level has no
    bracket, and its g counts every J of the term, so the function can recover nothing from that
    either.

    The function reads the last bracketed or braced group. In pair coupling the brace holds K and
    the bracket J ('2p5(2P*<1/2>)3d_2{3/2}o[1]'); a name with a brace and nothing after it gives
    J there ('2s2_2p(2P<1/2>)4f_2{5/2}e'). Both come out correct that way. A check against g for
    every such level in the corpus confirms this.

    Not every trailing bracket is a J. Si X and S X number their levels in brackets instead
    ('2p3p3Pe[3]' with g = 5, and a 3P term has no J = 3). A few single levels elsewhere do the
    same. Pass the level's g, and the function returns the value only where g == 2J + 1, which is
    what J means. Any other value is some other bracketed number and gives None.
    """
    match = re.search(r"[\[{](\d+)(?:/(\d+))?[\]}]\w*$", levelname)
    if match is None:
        return None

    numerator, denominator = match.group(1), match.group(2)
    if denominator is None:
        j = float(numerator)
    elif denominator == "2":
        j = float(numerator) / 2.0
    else:
        return None  # only halves are physical, so this is some other bracketed quantity

    if g is not None and abs(g - (2 * j + 1)) > 1e-6:
        return None  # the bracket held something other than J

    return j


def get_term_as_tuple(config: str) -> tuple[int, int, int]:
    """Read the LS term of a Hillier level name as (2S+1, L, parity), parity 0 even and 1 odd.

    Returns -1 for any component that it cannot read. The readers log such a value and do not
    treat it as an error. get_level_parity() works out the parity separately, so the parity can
    still come back when the term itself is unreadable.
    """
    parity = get_level_parity(config)
    config = config.split("[", maxsplit=1)[0]

    if "{" in config and "}" in config:  # JJ coupling, no L and S
        return (-1, -1, parity)

    lposition = -1
    l = -1
    for charpos, char in reversed(list(enumerate(config))):
        if char in lchars:
            lposition = charpos
            l = lchars.index(char)
            break
    # lposition == 0 leaves no room for the multiplicity. config[-1] would then wrap round to the
    # end of the name and read some other character as the multiplicity.
    if lposition < 1:
        return (-1, -1, parity)

    # The only L character can belong to a parenthesised parent term and not to the level, as in
    # '3d5(4D)4po[3]'. A report of the '(4D)' there would describe the parent and not this level.
    # An unclosed '(' before it tells the two cases apart.
    if config.rfind("(", 0, lposition) > config.rfind(")", 0, lposition):
        return (-1, -1, parity)

    # a malformed name just means the term is unreadable, which says nothing about the parity
    try:
        twosplusone = int(config[lposition - 1])  # one digit: a multiplicity of 10 or more would need two
    except ValueError:
        return (-1, -1, parity)

    return (twosplusone, l, parity)


def fortran_float_expr(text: pl.Expr) -> pl.Expr:
    """Parse a float that can have a Fortran D exponent in place of an E. A text that is not a float gives null."""
    return text.str.replace_all("D", "E", literal=True).cast(pl.Float64, strict=False)


def fortran_nint(value: float) -> int:
    """Round to the nearest integer as the Fortran function NINT, which rounds a half away from zero."""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def parse_transition_lines(dflines: pl.LazyFrame, filename: Path, flog) -> pl.DataFrame:
    """Read the oscillator strengths table of a CMFGEN file into a transition frame.

    A transition line names its two levels, and a level name can hold a dash. The parser
    therefore cuts the line at its first dash and at its last dash. The first dash separates the two
    names, and the last one separates the two level numbers of the "i-j" column. The parts
    between them keep their dashes, which the exponents of the f and the A values need.

    The file marks no end of the table. A line that is not a transition, e.g. a title, gives
    parts that fit neither layout below, and the filter drops it. The parser stops at a second
    'Oscillator strengths' title, because a file can hold two tables.

    flog gets the warning about transition ids that differ from their entry numbers.
    """
    # the parser reads only the first table, so a spelling mistake in a title must not hide the second one
    from_second_title = pl.col("line").str.contains(r"^\s*Osci(l|ll)ator strengths").fill_null(False).cum_max()

    # the expression doubles a line with no dash, because the parts of the empty middle join either side of it
    linewithspaces = (
        pl.when(pl.col("line").str.contains("-", literal=True))
        # the second pattern can only match at the last dash, and costs much less than the
        # equivalent greedy "^(.*)-" does
        .then(pl.col("line").str.replace("-", " ", literal=True).str.replace(r"-([^-]*)$", " ${1}"))
        .otherwise(pl.col("line") + "  " + pl.col("line"))
    )

    def part(index: int) -> pl.Expr:
        return pl.col("parts").list.get(index, null_on_oob=True)

    def as_float(index: int) -> pl.Expr:
        return fortran_float_expr(part(index))

    dftransitions = (
        dflines.filter(~from_second_title)
        .select(parts=linewithspaces.str.extract_all(r"\S+"))
        .with_columns(
            partcount=pl.col("parts").list.len(),
            f=as_float(2),
            A=as_float(3),
        )
        # the last two columns are absent from some files, which the transition id column follows.
        # A line that carries no number where the f and the A values belong is not a transition.
        .filter(
            ((pl.col("partcount") == 8) | ((pl.col("partcount") >= 10) & (part(-1) == "|")))
            & pl.col("f").is_not_null()
            & pl.col("A").is_not_null()
        )
        .select(
            namefrom=part(0),
            nameto=part(1),
            f=pl.col("f"),
            A=pl.col("A"),
            i=part(5).str.strip_chars_end("-").cast(pl.Int64),
            j=part(6).cast(pl.Int64),
            # the when() masks the id column before the cast, not after. The other layout can hold
            # a bar there, and polars evaluates both arms of a when(). Only the 8-part layout
            # supplies the id. In the wide layout token 7 holds the id in some files and a bar in
            # others, so the reader numbers those rows itself.
            hilliertransitionid=pl.when(pl.col("partcount") == 8)
            .then(part(7))
            .cast(pl.Int64)
            .fill_null(pl.int_range(pl.len(), dtype=pl.Int64) + 1),
        )
        .collect()
    )

    # one line per file, not one per transition: a file that numbers its transitions from 0 (O III
    # 19apr23) has a mismatch on every line
    mismatched = (
        dftransitions.select("hilliertransitionid")
        .with_row_index("entrynumber", offset=1)
        .filter(pl.col("hilliertransitionid") != pl.col("entrynumber"))
    )
    if not mismatched.is_empty():
        first_entry, first_id = mismatched.row(0)  # with_row_index() puts its column first
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: {mismatched.height:d} transition ids of {filename.name} differ from their entry numbers."
            f" The first is id {first_id:d} at entry {first_entry:d}.",
        )

    return dftransitions.cast(hillier_transition_schema)


def read_levels_and_transitions(atomic_number: int, ion_stage: int, flog) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """Read one ion, and rewrite its file as utf-8 first if CMFGEN wrote it in iso-8859-1.

    Python raises a UnicodeDecodeError for such a file, and polars raises a ComputeError. That
    function reads the file twice, once in Python and once with polars. The except clause covers
    both reads of the first call. rewrite_file_as_utf8() converts the file once, so the second
    call reads it.
    """
    commentcounts = flog.comment_counts() if isinstance(flog, IonLog) else None
    try:
        return read_levels_and_transitions_from_file(atomic_number, ion_stage, flog)
    except (UnicodeDecodeError, pl.exceptions.ComputeError):
        # a failure that the encoding does not explain belongs to the caller
        if not rewrite_file_as_utf8(hillier_osc_filename(atomic_number, ion_stage)):
            raise
        # The second read records each comment line again. Without this, the output files of
        # the run that converts the file would differ from those of each later run.
        if commentcounts is not None:
            flog.drop_comments_after(commentcounts)

    return read_levels_and_transitions_from_file(atomic_number, ion_stage, flog)


def hillier_osc_filename(atomic_number: int, ion_stage: int) -> Path:
    """Path of one ion's CMFGEN oscillator file, which holds its levels and its transitions."""
    return Path(
        hillier_ion_folder(atomic_number, ion_stage),
        ions_data[atomic_number, ion_stage].folder,
        ions_data[atomic_number, ion_stage].levelstransitionsfilename,
    )


def read_levels_and_transitions_from_file(
    atomic_number: int, ion_stage: int, flog
) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """Read one ion's levels and bound-bound transitions from its CMFGEN oscillator file.

    Returns the ionisation energy in eV, a level frame, and a transition frame. The reader drops
    the levels with no transitions. The reader takes the columns of the level table from the
    header that the file carries above it, so the layout varies by ion. See
    hillier_rowformat_noheader for the oldest files, which have no header.

    Here the transitions carry level names as keys. add_level_ids_forbidden() joins the level
    ids on afterwards, once the level frame has its ids.
    """
    hillier_ionization_energy_ev = 0.0

    if (atomic_number, ion_stage) in bare_nuclei:
        # a bare nucleus: a single dummy level, and no oscillator file to read
        return (
            hillier_ionization_energy_ev,
            pl.DataFrame(
                [
                    HillierEnergyLevel(
                        levelname="I",
                        # one state: ARTIS divides the Saha ratio of the ion below to this ion by this g
                        g=1.0,
                        energyabovegsinpercm=0.0,
                        lambdaangstrom=0.0,
                        hillierlevelid=1,
                        parity=0,
                        j=None,  # a bare nucleus, with no transitions for a J to bear on
                    )
                ],
                schema=hillier_level_schema,
                orient="row",
            ),
            pl.DataFrame(schema=hillier_transition_schema),
        )

    if (atomic_number, ion_stage) not in ions_data or atomic_number not in atomic_number_to_hillier_code:
        msg = (
            f"The cmfgen handler has no data for Z={atomic_number} ion_stage={ion_stage}"
            f" ({elsymbols[atomic_number]} {roman_numerals[ion_stage]}). ions_data in readhillierdata.py lists the"
            " CMFGEN ions."
        )
        raise ValueError(msg)

    filename = hillier_osc_filename(atomic_number, ion_stage)

    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"The levels and the transitions come from {path_in_data_folder(filename, hillier_folder)}.",
    )

    levelrows: list[HillierEnergyLevel] = []
    levels_without_parity: list[str] = []

    prev_line = ""
    # the loop below reads the header and the levels. polars reads the transitions, and starts
    # at the line after the last line that the loop read.
    linesread = 0
    expected_energy_levels = -1
    expected_transitions = -1
    row_format_energy_level = None
    format_date = "NOT_SPECIFIED"
    # threads=0 decompresses in this process. The default starts a process that writes into a
    # pipe. That process reports a broken pipe when the reader stops at the end of the level table.
    with xopen_check_extension(filename, threads=0) as fhillierosc:
        for line in fhillierosc:
            linesread += 1
            row = line.split()
            if (
                re.match(r"x*\*{5,}", line) and prev_line
            ):  # the x is not a mistake: one of the lines of stars starts with an x, and the match breaks without it
                if atomic_number == 26 and ion_stage == 8:  # Fe VIII has its own bespoke header...
                    print("Fe VIII has a bespoke header")
                    row_format_energy_level = "levelname g energyabovegsinpercm thresholdenergyev freqtentothe15hz lambdaangstrom hillierlevelid"
                else:
                    headerline = prev_line
                    headerline = headerline.replace("ID", "hillierlevelid")
                    headerline = headerline.replace("E(cm^-1)", "energyabovegsinpercm")
                    headerline = headerline.replace("10^15 Hz", "freqtentothe15hz")
                    headerline = headerline.replace("eV", "thresholdenergyev")
                    headerline = headerline.replace("Lam(A)", "lambdaangstrom")
                    headerline = headerline.replace("ARAD", "arad")
                    row_format_energy_level = "levelname " + " ".join(headerline.lower().split())

                print("File contains columns:")
                print(f"  {row_format_energy_level}")
            elif line.rstrip().endswith("!Number of energy levels"):
                expected_energy_levels = int(row[0])
                log_and_print(flog, f"The file header declares {expected_energy_levels:d} levels.")
            elif line.rstrip().endswith("!Number of transitions"):
                expected_transitions = int(row[0])
                log_and_print(flog, f"The file header declares {expected_transitions:d} transitions.")
            elif line.rstrip().endswith("!Ionization energy"):
                # the header gives the value in cm^-1 to the full precision of the file. The Lam(A)
                # column of the level table has four significant figures only.
                hillier_ionization_energy_ev = fortran_float(row[0]) * hc_in_ev_cm
                log_and_print(flog, f"The file header gives an ionisation energy of {row[0]} cm^-1.")
            elif len(row) == 3 and row[1] == "!Format" and row[2] == "date":
                format_date = row[0]
                print(f"Format date: {format_date}")

            if expected_energy_levels >= 0 and not row:
                break
            prev_line = line.strip()

        if not row_format_energy_level:
            # the files that predate the header also predate the format date line
            if format_date != "NOT_SPECIFIED":
                msg = f"{filename} gives a format date of {format_date} but carries no column header"
                raise ValueError(msg)
            row_format_energy_level = hillier_rowformat_noheader
            print("The file has no column header. The reader assumes these columns:")
            print(f"  {row_format_energy_level}")

        # the file columns vary by ion, so find where the ones we keep sit in each row
        headercolumns = row_format_energy_level.split()
        colindex = {colname: index for index, colname in enumerate(headercolumns)}
        levelcolcount = len(headercolumns)
        if len(colindex) != levelcolcount:
            # a repeated header token would silently shadow an earlier column's position
            msg = f"Level table header of {filename} contains duplicate column names: {row_format_energy_level}"
            raise ValueError(msg)
        missingcolumns = [colname for colname in hillier_required_filecolumns if colname not in colindex]
        if missingcolumns:
            msg = (
                f"The level table of {filename} does not have the {', '.join(missingcolumns)} column(s)."
                f" It has {row_format_energy_level}"
            )
            raise ValueError(msg)

        for line in fhillierosc:
            linesread += 1
            row = line.split()
            if len(row) == levelcolcount and all(map(isfloat, row[1:])):
                hillierlevelid = int(row[colindex["hillierlevelid"]].lstrip("-"))
                levelname = row[colindex["levelname"]]
                energyabovegsinpercm = fortran_float(row[colindex["energyabovegsinpercm"]])
                lambdaangstrom = fortran_float(row[colindex["lambdaangstrom"]])

                # the ground level's Lam(A) is the ionisation edge to four significant figures, so
                # it must agree with the header's value to that precision. A larger difference
                # means the header and the level table are not for the same ion or the same
                # energy zero. CMFGEN writes a negative Lam(A) for some levels, so the code takes
                # abs(). A header with no ionisation energy leaves 0.0 here. The check after the
                # loop reports that, and the comparison would divide by it.
                if not levelrows and lambdaangstrom != 0.0 and hillier_ionization_energy_ev > 0.0:
                    ionization_energy_from_lambda_ev = hc_in_ev_angstrom / abs(lambdaangstrom)
                    relative_difference = abs(ionization_energy_from_lambda_ev / hillier_ionization_energy_ev - 1.0)
                    if relative_difference > 1e-3:
                        log_comment(
                            flog,
                            ("adata",),
                            f"WARNING: the ground level Lam(A) {lambdaangstrom} gives an ionisation energy of"
                            f" {ionization_energy_from_lambda_ev:.5f} eV, but the header gives"
                            f" {hillier_ionization_energy_ev:.5f} eV",
                        )

                (twosplusone, _l, parity) = get_term_as_tuple(levelname)
                ismerged = parity < 0
                isjjcoupled = "{" in levelname and "}" in levelname

                if ismerged:
                    # No definite parity: a merged level, which is normal CMFGEN, or a name we
                    # could not read. Null rather than a number, so that add_level_ids_forbidden()
                    # cannot match it against another level's absent parity.
                    parity = None
                    levels_without_parity.append(levelname)
                    if isjjcoupled:
                        # a JJ coupling state names its parity with its last letter, so one with
                        # no parity is a name that the reader could not read
                        log_detail(
                            flog,
                            ("adata",),
                            "JJ coupling state with no parity",
                            f"WARNING: could not read the parity from the JJ coupling state '{levelname}'.",
                        )

                levelrows.append(
                    HillierEnergyLevel(
                        levelname=levelname,
                        g=float(row[colindex["g"]]),
                        energyabovegsinpercm=energyabovegsinpercm,
                        lambdaangstrom=lambdaangstrom,
                        hillierlevelid=hillierlevelid,
                        parity=parity,
                        j=get_level_j(levelname, g=float(row[colindex["g"]])),
                    )
                )

                # -1 means that the reader could not interpret the term. JJ-coupled names have no
                # LS term by construction, and the code below summarises merged levels once.
                # Neither is worth a line here. What remains is a name that we expected to read
                # and could not.
                if twosplusone == -1 and atomic_number > 1 and not isjjcoupled and not ismerged:
                    log_detail(
                        flog,
                        ("adata",),
                        "level name with no LS term",
                        f"The CMFGEN level name '{levelname}' has no LS term.",
                    )

                if hillierlevelid != len(levelrows):
                    msg = f"Hillier levels mismatch: id {hillierlevelid:d} found at entry number {len(levelrows):d}"
                    raise ValueError(msg)

            if re.match(r"^\s*Osci(l|ll)ator strengths", line) and len(levelrows) > 0:
                break

    log_and_print(flog, f"The reader got {len(levelrows):d} levels.")
    if levels_without_parity:
        # This is normal for ions with merged levels, so the log gets a count and a sample and
        # not a warning per level. H I and He II have only merged levels.
        log_comment(
            flog,
            ("adata", "transitiondata"),
            f"{len(levels_without_parity):d} of {len(levelrows):d} levels have no definite parity, e.g."
            f" {', '.join(levels_without_parity[:5])}. Every transition of such a level counts as"
            " permitted.",
        )
    if len(levelrows) != expected_energy_levels:
        msg = f"{filename} declares {expected_energy_levels} levels but has {len(levelrows)}"
        raise ValueError(msg)

    # not an assert: this guards the ionisation energy that adata.txt gets. A bare nucleus returns
    # above with 0.0, because it has no file to read one from.
    if hillier_ionization_energy_ev == 0.0:
        msg = f"{filename} has no '!Ionization energy' line in its header"
        raise ValueError(msg)

    # the rest of the file holds the transitions. polars reads them, not Python: one ion carries
    # half a million of them
    dftransitions = parse_transition_lines(scan_file_lines(filename, skip_lines=linesread), filename, flog)

    log_and_print(flog, f"The reader got {dftransitions.height:d} transitions.")
    if dftransitions.height != expected_transitions:
        msg = f"{filename} declares {expected_transitions} transitions but has {dftransitions.height}"
        raise ValueError(msg)

    hillier_ionization_energy_ev, levelrows = compare_ionization_energy_with_nist(
        atomic_number, ion_stage, hillier_ionization_energy_ev, levelrows, flog
    )

    # A level stays if a transition names it or if a row that read_coldata() takes from the collision
    # data file names it. A metastable level can have collision data and no radiative transition
    # (Ca VIII 3s_3p(3P)3d_4Fo[7/2]). The collision file can name a term with no J. read_coldata() shares
    # such a row over the J levels.
    collision_names = pl.Series(sorted(collision_file_level_names(atomic_number, ion_stage)), dtype=pl.String)
    # The file can also name an unsplit level with a J, and read_coldata() takes that as a line of the level.
    collision_names_no_j = collision_names.str.split("[").list.first()
    names_to_keep = pl.concat(
        [dftransitions["namefrom"], dftransitions["nameto"], collision_names, collision_names_no_j]
    )
    dfhillier_energy_levels = pl.DataFrame(levelrows, schema=hillier_level_schema, orient="row").filter(
        # implode(): polars deprecates is_in() with a bare Series of the same dtype
        pl.col("levelname").is_in(names_to_keep.implode())
        | pl.col("levelname").str.split("[").list.first().is_in(collision_names.implode())
    )

    return hillier_ionization_energy_ev, dfhillier_energy_levels, dftransitions


# the fit types that depend on the edge itself, and not only on the ratio of the frequency to the edge
edge_dependent_fit_types = frozenset({2, 3, 7, 8, 9})

# The ions whose oscillator file gives a wrong ionisation energy in its header. The reader takes
# the NIST value for these. The header of Sc I gives 64658 cm^-1 (8.0166 eV), which is 52922 cm^-1
# plus the Sc II level 3p6_4s2_1Se at 11736.36 cm^-1. NIST gives 6.5615 eV.
ions_with_nist_ionization_energy = frozenset({(21, 1)})

# A header value that differs from the NIST value by more than this fraction gets a warning
ionization_energy_warning_fraction = 0.02


def compare_ionization_energy_with_nist(
    atomic_number: int, ion_stage: int, ionization_energy_ev: float, levelrows: list[HillierEnergyLevel], flog
) -> tuple[float, list[HillierEnergyLevel]]:
    """Compare the ionisation energy of the file header with the NIST value.

    For an ion in ions_with_nist_ionization_energy, the function returns the NIST value. It also
    moves the Lam(A) of each level, because Lam(A) is the threshold to the ionisation limit of the
    header. A level that is then above the limit gets a negative Lam(A), as CMFGEN writes it. For
    another ion, the function returns the header value and writes a warning when the two values
    differ by more than ionization_energy_warning_fraction.
    """
    nist_ev = get_nist_ionization_energies_ev().get((atomic_number, ion_stage))
    if nist_ev is None:
        return ionization_energy_ev, levelrows

    if (atomic_number, ion_stage) in ions_with_nist_ionization_energy:
        shift_ev = ionization_energy_ev - nist_ev

        def moved_lambda(lambdaangstrom: float) -> float:
            if lambdaangstrom == 0.0:
                return 0.0
            edge_ev = hc_in_ev_angstrom / lambdaangstrom - shift_ev
            return 0.0 if edge_ev == 0.0 else hc_in_ev_angstrom / edge_ev

        log_comment(
            flog,
            ("adata", "phixsdata"),
            f"WARNING: the oscillator file gives an ionisation energy of {ionization_energy_ev:.4f} eV, but the"
            f" NIST value is {nist_ev:.4f} eV. The output takes the NIST value, and the threshold of each level"
            f" moves by {-shift_ev:.4f} eV.",
        )
        log_comment(flog, ("adata",), nist_ionization_energy_comment)
        return nist_ev, [row._replace(lambdaangstrom=moved_lambda(row.lambdaangstrom)) for row in levelrows]

    if abs(ionization_energy_ev / nist_ev - 1.0) > ionization_energy_warning_fraction:
        log_comment(
            flog,
            ("adata",),
            f"WARNING: the oscillator file gives an ionisation energy of {ionization_energy_ev:.4f} eV, and the"
            f" NIST value is {nist_ev:.4f} eV. The output keeps the value of the oscillator file.",
        )
    return ionization_energy_ev, levelrows


# the first part of the energy grid of the fit types 1, 4, 5, 6, 7 and 9 (fit_energy_grid()), as a
# multiple of the threshold energy. It has 1000 points from the threshold to 20.96 times the
# threshold, denser near the threshold.
fit_energy_div_threshold = 1 + 20 * (np.arange(0, 1.0, 0.001) ** 2)


@lru_cache(maxsize=8)
def fit_energy_grid(grid_end: float = 0.0) -> npt.NDArray[np.float64]:
    """Give the energy grid of the fit types 1, 4, 5, 6, 7 and 9, as a multiple of the threshold energy.

    grid_end is the largest multiple that the output grid needs. Up to the end of
    fit_energy_div_threshold, the grid is that array, so the default output grid gets the same
    tables for each value of grid_end. Above it, the grid continues to grid_end with the ratio
    of the last two points of that array (1.0019). The downsample would otherwise continue a table
    as nu^-3 above 20.96 times the threshold, and most fits do not fall as nu^-3.

    A constant ratio and not a constant step: the count of points then grows with the logarithm
    of grid_end. An output grid to 1e8 times the threshold needs 8000 more points, where a
    constant step would need 2.5e9.
    """
    lastpoint = fit_energy_div_threshold[-1]
    if grid_end <= lastpoint:
        return fit_energy_div_threshold
    ratio = lastpoint / fit_energy_div_threshold[-2]
    extrapoints = math.ceil(math.log(grid_end / lastpoint) / math.log(ratio))
    grid = np.concatenate((fit_energy_div_threshold, lastpoint * ratio ** np.arange(1, extrapoints + 1)))
    # the cache gives one array to each caller
    grid.flags.writeable = False
    return grid


# the labels of the cross section types for the log. Lines 10 to 18 of raw_subphot.f list the
# types 1 to 9. The references are Leibowitz, E. M. (1972), JQSRT, 12, 299-306,
# doi:10.1016/0022-4073(72)90048-9; Peach, G., Saraph, H. E., Seaton, M. J. (1988), J. Phys. B, 21,
# 3669-3683, doi:10.1088/0953-4075/21/22/006; Verner, D. A., Yakovlev, D. G. (1995), A&AS, 109,
# 125-133, bibcode 1995A&AS..109..125V.
phixs_type_labels = {
    0: "Constant (always zero?) [constant]",
    1: "Seaton formula fit [sigma_o, alpha, beta]",
    2: "Hydrogenic split l (z states, n > 11) [n, l_start, l_end]",
    3: "Hydrogenic pure n level (all l, n >= 13) [scale, n]",
    4: "Leibowitz (1972, JQSRT, 12, 299-306) polynomial fit for C IV s and p states (6 numbers)",
    5: "Opacity Project fits of Peach, Saraph and Seaton (1988, J. Phys. B, 21, 3669-3683) (5 numbers)",
    6: "Hummer fits to the opacity cross-sections for HeI",
    7: "Modified Seaton formula fit (cross section zero until offset edge)",
    8: "Modified hydrogenic split l (cross-section zero until offset edge) [n,l_start,l_end,nu_o]",
    9: "Verner & Yakovlev (1995, A&AS, 109, 125-133) ground state fits (multiple shells)",
    20: "Opacity Project: smoothed [number of data pairs]",
    21: "Opacity Project: scaled, smoothed [number of data pairs]",
    22: "energy in units of the threshold, cross section in megabarns [number of data points]."
    " CMFGEN has no branch for this type (sub_phot_gen.f) and gives zero, so the levels get no table",
}


# A header value below this is in 10^15 Hz. A value at or above it is in cm^-1.
# See excitation_energy_ev_of_header_value().
excitation_hz_unit_boundary = 10.0


def excitation_energy_ev_of_header_value(text: str) -> float:
    """Convert an "!Excitation energy of final state" header value to eV.

    This is the fallback of excitation_energy_ev_of_target(), which is more reliable. The unit
    of the header value is not the same in every phot file. Nearly every file that carries the
    line gives no unit with it. The two that do are the Si II files, which write "(10^15 Hz)".

    A census of every phot file of atomic_21jun23 gives 66 non-zero values. Four of them are
    below 10, for example O I 0.804 and Si II 6.51014, and those are in 10^15 Hz. The other 62
    run from 88.89 up, and those are in cm^-1.

    The value is therefore in 10^15 Hz below 10, and in cm^-1 at or above 10. The boundary is
    safe for this data set. 10 x 10^15 Hz is 41 eV, which is more than the excitation energy of
    every target in the corpus. 10 cm^-1 is 0.001 eV, which is far below the smallest non-zero
    cm^-1 value (88.89 cm^-1, the weighted mean of the N II ground term).
    """
    value = fortran_float(text)
    if value < excitation_hz_unit_boundary:
        return value * 1e15 * h_in_ev_seconds
    return value * hc_in_ev_cm


@cache
def get_upperion_levels_for_targets(
    atomic_number: int, ion_stage: int
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[float, ...], tuple[float, ...]] | None:
    """Names, separator-stripped names, g values and energies of the levels of one ion.

    The energies are in cm^-1 above the ground state, and the names carry no [J] suffix.
    Returns None where CMFGEN has no oscillator file for the ion.

    excitation_energy_ev_of_target() calls this for the ion above, one time for each phot file.
    The cache keeps one read of each oscillator file. The read goes to its own log buffer,
    because these lines belong to the upper ion and not to the ion under conversion.
    """
    ionfiles = ions_data.get((atomic_number, ion_stage))
    if ionfiles is None or not ionfiles.levelstransitionsfilename:
        return None

    _ionisation_energy_ev, dflevels, _dftransitions = read_levels_and_transitions(
        atomic_number, ion_stage, io.StringIO()
    )
    namesnoj = tuple(levelname.split("[")[0] for levelname in dflevels["levelname"].to_list())
    return (
        namesnoj,
        tuple(strip_name_separators(levelname) for levelname in namesnoj),
        tuple(dflevels["g"].to_list()),
        tuple(dflevels["energyabovegsinpercm"].to_list()),
    )


def excitation_energy_ev_of_target(atomic_number: int, ion_stage: int, targetlevelname: str) -> float | None:
    """Excitation energy of a photoionisation target, from the levels of the ion above, in eV.

    atomic_number and ion_stage name the ion that the phot file belongs to, so the levels come
    from ion_stage + 1. Returns None where that ion has no CMFGEN oscillator file, where no
    level of it matches the name, or where the matched levels have no statistical weight. The
    caller then falls back to the file header.

    This is more reliable than the header value. SIL/II/19apr23/phot_data_B writes 6.51014 for
    the target 3s_3p_3Po. That value is the g-weighted mean of the ionisation frequency of that
    term in SIL/III/19apr23/osc_data. The excitation energy of the term is 52984.4 cm^-1, which
    is 6.5692 eV.

    The name matching is the one of get_photoiontargetfractions(). A '/' in the name separates
    two spellings of the same target, and a level name that matches either one counts. A name
    that matches nothing goes through a second comparison with the separators removed.

    The target is a term, and the level list is J-split, so several levels match one name. The
    result is their g-weighted mean energy. get_photoiontargetfractions() shares a target
    fraction over such levels by g, so the mean by g is the energy of the same distribution.
    """
    upperion = get_upperion_levels_for_targets(atomic_number, ion_stage + 1)
    if upperion is None:
        return None
    namesnoj, strippednames, gvalues, energiespercm = upperion

    targetnames = targetlevelname.split("/")
    matches = [index for index, name in enumerate(namesnoj) if name in targetnames]
    if not matches:
        targetnames_stripped = [strip_name_separators(part) for part in targetnames]
        matches = [index for index, name in enumerate(strippednames) if name in targetnames_stripped]
    if not matches:
        return None

    gsum = sum(gvalues[index] for index in matches)
    if gsum <= 0.0:
        return None
    return sum(gvalues[index] * energiespercm[index] for index in matches) / gsum * hc_in_ev_cm


class PhotFileReader:
    """Read the photoionisation files of one CMFGEN ion, one file at a time.

    A file is a header, then one block for each level. A block starts with three marker
    lines: "!Configuration name", "!Type of cross-section" and "!Number of cross-section
    points". The data rows follow. The block ends at the next "!Configuration name" line, as in
    CMFGEN. A blank line ends the rows of a table, but it does not end the block. The rows of a
    fit type hold one number each. The rows of a tabulated type (20, 21) hold an energy in units
    of the threshold and a cross section in Megabarns.

    One polars pass cuts every line into its tokens and parses the first two as floats. 94% of
    a phot file is two-column data. A Python loop over those lines was the largest cost of a
    cmfgen build after the downsample. The lines with a "!..." marker and the blank lines
    are the events. read_file() walks those in Python and takes the data rows of each block as
    a slice of the parsed columns.

    The ion-wide state stays on the instance across the files. That state is the tables and
    the target of each file, the J-splitting mode, the level names of each type, and the types
    that the reader does not evaluate.
    """

    def __init__(
        self,
        atomic_number: int,
        ion_stage: int,
        photfilecount: int,
        lambdaangstroms: list[float],
        firstlevelindex_of_levelname: dict[str, int],
        firstlevelindex_of_levelnamenoJ: dict[str, int],
        flog,
        levelnames: list[str] | None = None,
        fit_grid_end: float = 0.0,
    ) -> None:
        """Set up the reader for one ion. The level lookups come from read_phixs_tables().

        fit_grid_end is the largest multiple of the threshold energy that the output grid needs
        (fit_energy_grid()).
        """
        self.fit_grid_end = fit_grid_end
        self.atomic_number = atomic_number
        self.ion_stage = ion_stage
        # charge of the ion that remains, i.e. CMFGEN's ZION (= ZXzV from the oscillator file,
        # which equals the ion stage for every ion here)
        self.zion = ion_stage
        self.lambdaangstroms = lambdaangstroms
        self.firstlevelindex_of_levelname = firstlevelindex_of_levelname
        self.firstlevelindex_of_levelnamenoJ = firstlevelindex_of_levelnamenoJ
        self.flog = flog

        self.phixstables: list[dict[str, np.ndarray]] = [{} for _ in range(photfilecount)]
        # Without J splitting, a fit of an edge-dependent type gets one table for each level of its
        # name. Each table has the edge of its level (see store_fit()). The key is the name and the level id.
        self.leveltables: list[dict[tuple[str, int], np.ndarray]] = [{} for _ in range(photfilecount)]
        # every level id of each name without its [J], for store_fit()
        self.levelindices_of_levelnamenoJ: dict[str, list[int]] = {}
        self.levelnames = levelnames or []
        # the edge [Ry] of each table in phixstables, for shared_table_at_level_edge()
        self.shared_edge_ryd: list[dict[str, float]] = [{} for _ in range(photfilecount)]
        for levelindex, levelname in enumerate(self.levelnames):
            self.levelindices_of_levelnamenoJ.setdefault(levelname.split("[")[0], []).append(levelindex)
        self.phixstargets: list[str] = ["" for _ in range(photfilecount)]
        self.j_splitting_on = False
        # the level matching after the files uses one mode for the whole ion. Every phot file of
        # the ion must therefore declare the same J-splitting mode. None means no file declared
        # one yet.
        self.j_splitting_seen: bool | None = None
        # sets, not lists: the log reports only the distinct level count per type. A list needed
        # a linear scan per record to remove duplicates, which is quadratic in the level count.
        self.phixs_type_levels: defaultdict[int, set[str]] = defaultdict(set)
        self.unknown_phixs_types: list[int] = []

        self._reset_file_state()
        self.lines = pl.Series("line", [], dtype=pl.String)
        self.ncols = np.empty(0, dtype=np.int64)
        self.f0 = np.empty(0)
        self.f1 = np.empty(0)

    def _reset_file_state(self) -> None:
        """Clear the state of one phot file and of the block inside it.

        __init__ and read_file() both call this. One list of these fields prevents a new field
        that reaches only one of the two, which leaks the state of one file into the next.
        """
        self.filenum = 0
        self.photfilename = ""
        self.lowerlevelindex = -1
        self.lowerlevelname = ""
        self.targetlevelname = ""
        self.numpointsexpected = 0
        # store_table() replaces numpointsexpected by the point count of the table. This field keeps
        # the count that the "!Number of cross-section points" line declares.
        self.declared_numpoints = 0
        self.crosssectiontype = -1
        # whether the current level already has a "!Type of cross-section" line
        self.level_has_type = False
        # whether the current level already has a "!Number of cross-section points" line
        self.level_has_count = False
        # whether the current level has a row of numbers after its type line and its count line
        self.level_has_rows = False
        # ignore_rest_of_level() sets this, and the next level name clears it
        self.ignoring_rest_of_level = False
        # the rows of the current fit block after its declared count of numbers
        self.extra_fit_rows = 0
        self.fitcoefficients: list[t.Any] = []
        # the points of the current tabulated block, in file order
        self.pending_energyryd: list[np.ndarray] = []
        self.pending_sigma: list[np.ndarray] = []
        # the name and the declared size of the block those points belong to. A file can start
        # the next block with no blank line. The state then names the next level already.
        self.pending_levelname = ""
        self.pending_numpoints = 0
        self.thresholdenergyryd = 0.0
        # excitation energy of this file's target level, in eV. None means that
        # resolve_excitation_energy() did not run yet for this file.
        self.excitation_energy_ev: float | None = None
        # the header value of the current file, in eV, which is the fallback of the resolver
        self.excitation_header_ev = 0.0
        # the level names of the current file whose edge is zero or below, in file order. The
        # counters below hold the rows of the current file that repeat an energy. read_file()
        # logs one line for each of the two.
        self.levels_without_edge: dict[str, None] = {}
        # the level names of the current file that the oscillator file does not have, in file order
        self.levels_not_in_oscillator: dict[str, None] = {}
        self.duplicate_energy_rows = 0
        self.duplicate_energy_first: tuple[str, float] | None = None
        # the count of lines before the header of the current file that name no target
        self.lines_without_target = 0
        # set to skip the problem lines in Fe VIII and Ni X phot_data_A (see take_event_line)
        self.in_header = False

    def resolve_excitation_energy(self) -> float:
        """Give the excitation energy of the current file's target, in eV.

        The resolution runs one time for each file, and this returns the stored value after that.

        CMFGEN reads the phot file of route PHOT_ID from the name suffix A, B, C and so on
        (rdphot_gen_v2.f line 150). The first file of an ion is therefore route 1. For that
        route CMFGEN sets EXC_FREQ = 0 (rdphot_gen_v2.f line 282) and discards the header value.
        The edge of the route is then Lam(A), which is already the threshold to the lowest level
        of the ion above.

        For a later route CMFGEN resolves the energy from the level list of the ion above
        (rdphot_gen_v2.f line 612). The header value is the fallback (lines 615 and 619). This
        reader follows that rule. The resolver reads the ion above, so call this only where the
        edge of a level is needed. A file with no level block then reads no other ion.

        redirect_stdout(): the read of the ion above writes its own log lines through
        log_and_print(), which prints. Those lines belong to the ion above and not to the ion
        under conversion, so they go to the log file with a prefix and not to the
        terminal. A notice of that read, for example a file rewritten as utf-8, stays on record.
        """
        if self.excitation_energy_ev is not None:
            return self.excitation_energy_ev

        if self.filenum == 0:
            self.excitation_energy_ev = 0.0
            return self.excitation_energy_ev

        upperion_output = io.StringIO()
        with contextlib.redirect_stdout(upperion_output):
            excitation_energy_ev = excitation_energy_ev_of_target(
                self.atomic_number, self.ion_stage, self.targetlevelname
            )
            upperion_known = get_upperion_levels_for_targets(self.atomic_number, self.ion_stage + 1) is not None
        self.flog.writelines(
            f"(upper ion, for the phixs targets) {line}\n" for line in upperion_output.getvalue().splitlines()
        )
        if excitation_energy_ev is not None:
            self.excitation_energy_ev = excitation_energy_ev
            return self.excitation_energy_ev

        self.excitation_energy_ev = self.excitation_header_ev
        reason = (
            f"no level of the ion above matches the photoionisation target {self.targetlevelname}"
            if upperion_known
            else "CMFGEN has no oscillator file for the ion above"
        )
        log_comment(
            self.flog,
            ("phixsdata",),
            f"WARNING: {reason}, so the reader takes the excitation energy from the {self.photfilename} header",
        )
        return self.excitation_energy_ev

    def edge_lambda_angstrom(self, levelindex: int | None = None) -> float | None:
        """Threshold wavelength of the current level for the route of the current file.

        CMFGEN evaluates every fit at EDGE = GS_EDGE + EXC_FREQ (sub_phot_gen.f lines 182 and
        215). GS_EDGE is the threshold of the level to the ground state of the ion above, which
        the oscillator file gives as Lam(A). CMFGEN keeps the sign of that value, and a level
        above the ionisation limit has a negative one. EXC_FREQ is the excitation energy of the
        target level of the route. A zero Lam(A) gives no threshold at all.

        The fit functions take a wavelength, so this converts that edge. Returns None where the
        edge is zero or below, and records the level. CMFGEN divides the frequency by the edge
        (sub_phot_gen.f line 228), which gives no useful cross section for such a level. The
        caller then stores no table, and read_file() logs one summary line for each file.

        Returns None also for a level name that the oscillator file does not have. Such a level
        has no edge to read, and nothing could use its table (see take_event_line()).
        """
        if self.lowerlevelindex < 0:
            return None
        excitation_energy_ev = self.resolve_excitation_energy()
        lambda_angstrom = self.lambdaangstroms[self.lowerlevelindex if levelindex is None else levelindex]
        edge_ev = 0.0 if lambda_angstrom == 0.0 else hc_in_ev_angstrom / lambda_angstrom + excitation_energy_ev
        if edge_ev <= 0.0:
            if levelindex is None or levelindex >= len(self.levelnames):
                self.levels_without_edge[self.lowerlevelname] = None
            else:
                self.levels_without_edge[self.levelnames[levelindex]] = None
            return None
        return hc_in_ev_angstrom / edge_ev

    def read_file(self, filenum: int, filename: Path, photfilename: str) -> None:
        """Read one phot file into self.phixstables[filenum] and self.phixstargets[filenum]."""
        self._reset_file_state()
        self.filenum = filenum
        self.photfilename = photfilename

        line = pl.col("line").fill_null("")
        parts = line.str.extract_all(r"\S+")
        dftokens = (
            scan_file_lines(filename)
            .select(
                line,
                is_event=line.str.contains("!", literal=True) | (line.str.strip_chars().str.len_chars() == 0),
                ncols=parts.list.len(),
                # to_numpy() below turns the null of a token that is not a float into NaN
                **{f"f{column}": fortran_float_expr(parts.list.get(column, null_on_oob=True)) for column in (0, 1)},
            )
            .collect()
        )
        self.lines = dftokens["line"]
        self.ncols = dftokens["ncols"].to_numpy()
        self.f0 = dftokens["f0"].to_numpy()
        self.f1 = dftokens["f1"].to_numpy()

        segment_start = 0
        for event_row, event_line in dftokens.with_row_index().filter("is_event").select("index", "line").iter_rows():
            # the data rows between the previous event and this one belong to the current block
            self.take_data_rows(segment_start, event_row)
            segment_start = event_row + 1
            self.take_event_line(event_line)

        self.take_data_rows(segment_start, len(self.lines))
        self.finish_tabulated_block(validate=False)
        self.finish_fit_block()

        # one summary for the file, and not one line for each level or each row
        if self.levels_without_edge:
            log_comment(
                self.flog,
                ("phixsdata",),
                f"WARNING: {len(self.levels_without_edge)} level names of {photfilename} have a threshold energy of"
                f" zero or below, so they get no cross section."
                f" The first is {next(iter(self.levels_without_edge))}.",
            )
        if self.lines_without_target:
            log_comment(
                self.flog,
                ("phixsdata",),
                f"WARNING: {self.lines_without_target} lines before the header of {photfilename} name no"
                " photoionisation target, so the reader skipped them.",
            )
        # The log file only. The phot files can cover levels that the oscillator file does not,
        # and the output files hold no table for such a level.
        if self.levels_not_in_oscillator:
            log_and_print(
                self.flog,
                f"{len(self.levels_not_in_oscillator)} level names of {photfilename} are not levels of the"
                f" oscillator file, so the reader skipped their tables. The first is"
                f" {next(iter(self.levels_not_in_oscillator))}.",
            )
        if self.duplicate_energy_first is not None:
            duplicate_levelname, duplicate_energy = self.duplicate_energy_first
            log_comment(
                self.flog,
                ("phixsdata",),
                f"WARNING: the first column of the photoionisation tables of {photfilename} repeats an energy on"
                f" {self.duplicate_energy_rows} rows. The first is the energy {duplicate_energy} of"
                f" {duplicate_levelname}.",
            )

        # a file with no "!Cross-section unit" line never leaves the header state. The reader
        # then skipped every level block with a warning, and the file gave no cross sections.
        if not self.in_header:
            msg = f"{photfilename} has no '!Cross-section unit' line, so the reader read none of its cross sections"
            raise ValueError(msg)

    def take_event_line(self, line: str) -> None:
        """Apply one blank line or one line with a "!..." marker to the state."""
        row = line.split()
        if not row:
            # The points of a table must match the declared count here. The level itself continues,
            # because CMFGEN skips blank lines and searches for the next level name.
            self.finish_tabulated_block(validate=True)
            return

        if len(row) >= 2 and " ".join(row[-4:]) == "!Final state in ion":
            # CMFGEN removes the blanks of the name (rdphot_gen_v2.f), so '2s2s1Se / 2s2_1Se' gives two
            # spellings. A bracket alone after the name (Sc III '3p6_1Se            [') is not a part of it.
            self.targetlevelname = "".join(token for token in row[:-4] if token not in {"[", "]"})
            log_comment(
                self.flog,
                ("phixsdata",),
                f"The photoionisation target of {self.photfilename} is {self.targetlevelname}.",
            )
            if "[" in self.targetlevelname:
                msg = f"target level {self.targetlevelname} contains a bracket (is J-split?)"
                raise ValueError(msg)
            # phixstargets is a list with the target name of each phot file of the ion, in file
            # order. Each file has one target. A second target line in one file would give the
            # tables before that line to the wrong target.
            if self.phixstargets[self.filenum]:
                msg = f"{self.photfilename} has more than one '!Final state in ion' line"
                raise ValueError(msg)
            if self.targetlevelname in self.phixstargets:
                msg = f"Multiple phixs files for the same target configuration {self.targetlevelname}"
                raise ValueError(msg)
            self.phixstargets[self.filenum] = self.targetlevelname

        if len(row) >= 2 and " ".join(row[-3:]) == "!Split J levels":
            if row[0].lower() in {"true", "false"}:
                new_j_splitting_on = row[0].lower() == "true"
                if self.j_splitting_seen is not None and new_j_splitting_on != self.j_splitting_seen:
                    msg = "The ion's phot files disagree about J-splitting"
                    raise ValueError(msg)
                self.j_splitting_seen = new_j_splitting_on
                self.j_splitting_on = new_j_splitting_on
                if self.j_splitting_on:
                    log_comment(self.flog, ("phixsdata",), f"{self.photfilename} specifies J-splitting = true.")
            else:
                msg = f'J-splitting is not "true" or "false": "{row[0]}"'
                raise ValueError(msg)

        if (len(row) >= 2 and " ".join(row[-2:]) == "!Configuration name") or " ".join(
            row[-3:]
        ) == "!Configuration name [*]":
            if not self.in_header:
                # the log gets each line, and the comment block gets the one summary of read_file()
                log_and_print(
                    self.flog,
                    f"WARNING: no photoionisation target ({line.strip()}). The reader skips to the next line",
                )
                self.lines_without_target += 1
                # Fe VIII and Ni X phot_data_A have lines before the header that end in
                # "!Configuration name" and are not level blocks
                return

            # a file can start the next block with no blank line
            self.finish_fit_block()
            self.lowerlevelname = row[0]
            # with J splitting the name (with any [J] suffix) maps to exactly one level.
            # Without it, strip the suffix so that the table covers the configuration.
            if not self.j_splitting_on and "[" in self.lowerlevelname:
                self.lowerlevelname = self.lowerlevelname.split("[")[0]
            self.fitcoefficients = []
            self.numpointsexpected = 0
            self.declared_numpoints = 0
            self.crosssectiontype = -1
            self.level_has_type = False
            self.level_has_count = False
            self.level_has_rows = False
            self.ignoring_rest_of_level = False
            # take the first level that matches (without J splitting, several can differ by
            # J). A name with no level that matches gets the index -1, and edge_lambda_angstrom()
            # then gives no edge, so the reader builds no table for it. The phot files can cover
            # levels that the oscillator file does not. The levelindices_of_matchname mapping in
            # read_phixs_tables() would find no level for such a table. This is therefore not an
            # error, and read_file() logs one line for each file.
            self.lowerlevelindex = (
                self.firstlevelindex_of_levelname if self.j_splitting_on else self.firstlevelindex_of_levelnamenoJ
            ).get(self.lowerlevelname, -1)
            if self.lowerlevelindex < 0:
                self.levels_not_in_oscillator[self.lowerlevelname] = None
            if not self.targetlevelname:
                msg = f"{self.photfilename} names a level before its '!Final state in ion' line"
                raise ValueError(msg)

        if len(row) >= 2 and " ".join(row[1:]).startswith("!Excitation energy of final state"):
            # Only the fallback of resolve_excitation_energy() reads this value. CMFGEN discards
            # it for the first file of an ion, and prefers the levels of the ion above for a
            # later file. The value is not reliable: SIL/II/19apr23/phot_data_B writes 6.51014,
            # which is the ionisation frequency of the target and not its excitation energy.
            self.excitation_header_ev = excitation_energy_ev_of_header_value(row[0])

        if len(row) >= 2 and " ".join(row[-3:]) == "!Screened nuclear charge":
            # CMFGEN's ZION comes from the oscillator file: RDPHOT_GEN_V2 never reads
            # this field, and the two disagree for 18 of the files that ions_data reads. Keep
            # ion_stage (which matches the oscillator value for every ion in ions_data) and report it.
            zion_from_photfile = int(fortran_float(row[0]))
            if zion_from_photfile != self.ion_stage:
                log_comment(
                    self.flog,
                    ("phixsdata",),
                    f"WARNING: the screened nuclear charge {zion_from_photfile} in {self.photfilename}"
                    f" disagrees with ion_stage {self.ion_stage}. The reader ignores it.",
                )

        if len(row) >= 2 and " ".join(row[1:]) == "!Number of cross-section points":
            if not self.lowerlevelname or self.ignoring_rest_of_level:
                return
            if self.level_has_count or self.level_has_rows:
                self.ignore_rest_of_level("!Number of cross-section points")
                return
            # a new block of points starts, so the reader stores a block that no blank line ended as it is
            self.finish_tabulated_block(validate=False)
            self.numpointsexpected = int(row[0])
            self.declared_numpoints = self.numpointsexpected
            self.level_has_count = True

        if len(row) >= 2 and " ".join(row[1:]) == "!Cross-section unit":
            self.in_header = True  # All phot_data_* in 19apr23 have this line
            if row[0] != "Megabarns":
                msg = f"Wrong cross section unit: {row[0]}"
                raise ValueError(msg)

        if len(row) >= 2 and " ".join(row[1:]) == "!Type of cross-section":
            if not self.lowerlevelname or self.ignoring_rest_of_level:
                return
            if self.level_has_type:
                self.ignore_rest_of_level("!Type of cross-section")
                return
            self.level_has_type = True
            # CMFGEN reads the count after the type line, so that count replaces one before the type line
            self.level_has_count = False
            self.crosssectiontype = int(row[0])
            self.phixs_type_levels[self.crosssectiontype].add(self.lowerlevelname)
            # dropped here, once, and not on the next "!Configuration name" line: two blocks can
            # follow each other with no blank line between them
            if not self.type_is_known():
                self.note_unknown_type()

    def finish_fit_block(self) -> None:
        """End the numbers of the current fit block. Check their count, and log the rows after that count.

        The caller runs this at each end of a block:

        - the next "!Configuration name" line;
        - a second "!Type of cross-section" or "!Number of cross-section points" line of the level;
        - the end of the file.

        A block can end at more than one of these lines, so the count of the rows goes back to zero.
        """
        self.check_fit_is_complete()
        if self.extra_fit_rows:
            self._log_block_detail(
                "fit block with more rows than it declares",
                f"WARNING: {self.lowerlevelname} in {self.photfilename} declares a count of {self.declared_numpoints:d}"
                f" for cross section type {self.crosssectiontype}. The block has more rows of numbers than that count"
                f" ({self.extra_fit_rows:d} more). The reader ignores them, as CMFGEN does.",
            )
            self.extra_fit_rows = 0

    def _log_block_detail(self, kind: str, strout: str) -> None:
        """Log a detail line about the current block. The comment block gets it only for a level of the output."""
        if self.lowerlevelindex < 0:
            log_and_print(self.flog, strout)
        else:
            log_detail(self.flog, ("phixsdata",), kind, strout)

    def ignore_rest_of_level(self, marker: str) -> None:
        """Keep the first set of type, count and numbers of the level, and ignore the lines up to the next level.

        For each level, CMFGEN reads one type line, the count on the line after it, and that count of
        numbers. It then searches for the next "Configuration name" line (rdphot_gen_v2.f, lines
        626-679). It thus ignores a second set of lines in one level. The first set must be complete.
        """
        self.finish_tabulated_block(validate=False)
        self.finish_fit_block()
        if not self.level_has_rows and (self.declared_numpoints > 0 or not self.level_has_count):
            msg = (
                f"{self.lowerlevelname} in {self.photfilename} has a second '{marker}' line before the numbers of its"
                " first set"
            )
            raise ValueError(msg)
        self._log_block_detail(
            "level with a second set of type and count",
            f"WARNING: {self.lowerlevelname} in {self.photfilename} has a second '{marker}' line. The reader keeps"
            " the first set of the level and ignores the lines up to the next level, as CMFGEN does.",
        )
        self.ignoring_rest_of_level = True

    def check_fit_is_complete(self) -> None:
        """Stop the run if the block of an analytic fit ends before the count of numbers that it declares.

        take_fit_coefficient() and take_vy95_row() make a table only when the count is complete.
        A file that stops in a block, or a block with a missing row, would thus give the level no
        table and no message. finish_fit_block() runs this at each end of a block.

        CMFGEN reads the numbers of a block with a Fortran list-directed read. That read continues
        on the next lines up to the declared count. A short block thus stops CMFGEN at the next
        level name, or it takes a number from a marker line. The reader stops in both cases.

        The check uses the count of the "!Number of cross-section points" line, and not the count
        of the fit type. Many files declare one number, a zero, for a type 1 level with no cross
        section, and such a block is complete.

        The check does not apply to type 0, which gives no table. Its row can hold two numbers
        (CARB/II/14jul98/c2phot_a.dat), and take_data_rows() counts only a row with one number.
        """
        if not self.lowerlevelname or self.crosssectiontype in {-1, 0, 20, 21} or not self.type_is_known():
            return
        numbers_in_row = 8 if self.crosssectiontype == 9 else 1
        count = len(self.fitcoefficients) * numbers_in_row
        if count < self.declared_numpoints:
            msg = (
                f"Z={self.atomic_number}, ion_stage={self.ion_stage}, lowerlevel={self.lowerlevelname},"
                f" crosssectiontype={self.crosssectiontype} in {self.photfilename}: the block declares"
                f" {self.declared_numpoints:d} fit coefficients but ends after {count:d}"
            )
            raise ValueError(msg)

    def type_is_known(self) -> bool:
        """Whether the current cross section type is one that this reader reads or evaluates.

        Type 22 is not one. Only the Sc II file has it, and CMFGEN gives zero for it.
        """
        return self.crosssectiontype in phixs_fit_functions or self.crosssectiontype in {0, 2, 3, 8, 9, 20, 21}

    def note_unknown_type(self) -> None:
        """Record a cross section type that this reader does not evaluate, and drop its block."""
        if self.crosssectiontype not in self.unknown_phixs_types:
            self.unknown_phixs_types.append(self.crosssectiontype)
        self.fitcoefficients = []
        self.numpointsexpected = 0

    def finish_tabulated_block(self, validate: bool) -> None:
        """Store the points of the tabulated block that ends here.

        A blank line ends a block, and then the point count must match the declared one.
        Without a blank line the reader stores a short block as read, with a warning.
        """
        if not self.pending_energyryd:
            return
        energyryd = np.concatenate(self.pending_energyryd)
        sigma = np.concatenate(self.pending_sigma)
        self.pending_energyryd = []
        self.pending_sigma = []
        if len(energyryd) != self.pending_numpoints and (validate or len(energyryd) > self.pending_numpoints):
            msg = (
                f"Z={self.atomic_number}, ion_stage={self.ion_stage}, lowerlevel={self.pending_levelname},"
                f" crosssectiontype={self.crosssectiontype}: the block declares {self.pending_numpoints:d}"
                f" cross section rows but has {len(energyryd):d}"
            )
            raise ValueError(msg)
        if len(energyryd) < self.pending_numpoints:
            log_detail(
                self.flog,
                ("phixsdata",),
                "short cross section block",
                f"WARNING: {self.pending_levelname} declares {self.pending_numpoints:d} cross section rows but"
                f" the block ends after {len(energyryd):d}",
            )
        energyryd, sigma = self.start_at_threshold(energyryd, sigma)
        # the rows the file gave, and no zero rows up to the declared count. The downsample
        # takes the energy column as sorted, and a zero energy after the last row would break that.
        self.phixstables[self.filenum][self.pending_levelname] = np.column_stack((energyryd, sigma))
        self.shared_edge_ryd[self.filenum][self.pending_levelname] = self.thresholdenergyryd

    def start_at_threshold(
        self, energyryd: npt.NDArray[np.float64], sigma: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Give a tabulated table that starts at the threshold: with no row below it, and with a row at it.

        reduce_phixs_tables_worker() takes the first energy of a table as its threshold, so that
        energy must be the threshold. CMFGEN uses a table only at frequencies at or above the edge
        (sub_phot_gen.f). It reads the value at the edge by linear interpolation between the rows.
        13759 of the 31647 tabulated tables of the CMFGEN data start below x = 1. A table that ends
        below the threshold continues as nu^-3 from its last row, as in CMFGEN.

        181 tables start above x = 1, for example the tables of K I at x = 1.01. Below the first
        row, the index search of CMFGEN stops at the first two rows (sub_phot_gen.f, lines 246-271).
        The linear interpolation then continues the line of those rows down to the edge (lines
        380-385). The reader adds a row at the threshold from that line. A cross section cannot be
        negative. If the line is below zero at the threshold, the table is zero up to the point
        where the line is zero.
        """
        x = energyryd / self.thresholdenergyryd

        def sigma_at_threshold(index: int) -> float:
            """Give the value at x = 1 of the line through the rows index and index + 1."""
            fraction = (1.0 - x[index]) / (x[index + 1] - x[index])
            return float(sigma[index] + fraction * (sigma[index + 1] - sigma[index]))

        # a tolerance, because x = 1 of the file comes back from a product and a division
        if x[0] > 1.0 + 1e-12:
            starttext = f"The table of {self.pending_levelname} starts at 1 + {x[0] - 1.0:.2g} times the threshold."
            # two first rows at one energy give no line, and a table of one row has none
            sigma_on_line = sigma_at_threshold(0) if len(x) > 1 and x[1] > x[0] else float(sigma[0])
            if sigma_on_line < 0.0:
                log_detail(
                    self.flog,
                    ("phixsdata",),
                    "table that starts above the threshold, with a line below zero",
                    f"{starttext} The line through the first two rows is below zero at the threshold. The reader adds"
                    " rows of zero from the threshold to the point where the line is zero. CMFGEN has no such limit.",
                )
                # A row of zero at the threshold alone would give a ramp from there to the first row.
                # The line is zero at this x, which is between the threshold and the first row. A first
                # row below zero has no such line, and then the table is zero up to that row.
                rises = len(x) > 1 and sigma[1] > sigma[0]
                x_of_zero = (
                    float(np.clip(x[0] - sigma[0] * (x[1] - x[0]) / (sigma[1] - sigma[0]), 1.0, x[0]))
                    if rises
                    else x[0]
                )
                return (
                    np.concatenate(([self.thresholdenergyryd, x_of_zero * self.thresholdenergyryd], energyryd)),
                    np.concatenate(([0.0, 0.0], sigma)),
                )
            log_detail(
                self.flog,
                ("phixsdata",),
                "table that starts above the threshold",
                f"{starttext} The reader adds a row at the threshold on the line through the first two rows, as"
                " CMFGEN does.",
            )
            return (
                np.concatenate(([self.thresholdenergyryd], energyryd)),
                np.concatenate(([sigma_on_line], sigma)),
            )
        if x[0] >= 1.0 - 1e-12:
            return energyryd, sigma
        above = np.flatnonzero(x >= 1.0 - 1e-12)
        starttext = f"The table of {self.pending_levelname} starts at {x[0]:.4g} times the threshold."
        if above.size == 0:
            log_detail(
                self.flog,
                ("phixsdata",),
                "table that ends below the threshold",
                f"{starttext} All its rows are below the threshold, so the reader continues the table as nu^-3 from"
                " its last row, as CMFGEN does.",
            )
            sigma_at_edge = phixs_nu_cubed_tail(float(sigma[-1]), float(x[-1]), 1.0)
            return np.array([self.thresholdenergyryd]), np.array([sigma_at_edge])
        first = int(above[0])
        if abs(x[first] - 1.0) <= 1e-12:
            log_detail(
                self.flog,
                ("phixsdata",),
                "table with a row at the threshold",
                f"{starttext} The reader drops the rows below the threshold.",
            )
            return energyryd[first:], sigma[first:]
        log_detail(
            self.flog,
            ("phixsdata",),
            "table that starts below the threshold",
            f"{starttext} The reader drops the rows below the threshold and adds a row at the threshold by linear"
            " interpolation, as CMFGEN does.",
        )
        return (
            np.concatenate(([self.thresholdenergyryd], energyryd[first:])),
            np.concatenate(([sigma_at_threshold(first - 1)], sigma[first:])),
        )

    def take_data_rows(self, start: int, end: int) -> None:
        """Read the data rows start to end - 1 into the current block."""
        if self.crosssectiontype == -1 or start >= end or self.ignoring_rest_of_level:
            return
        seg_ncols = self.ncols[start:end]
        seg_f0 = self.f0[start:end]

        if self.crosssectiontype in {20, 21}:
            self.take_tabulated_rows(seg_ncols, seg_f0, self.f1[start:end])
        elif self.crosssectiontype == 9:
            if self.numpointsexpected > 0:
                if self.declared_numpoints % 8 != 0:
                    # the same check as rdphot_gen_v2.f, lines 665-669
                    msg = (
                        f"{self.lowerlevelname} in {self.photfilename} declares a count of {self.declared_numpoints:d} for"
                        " cross section type 9, which is not a multiple of 8. CMFGEN stops for such a block."
                    )
                    raise ValueError(msg)
                # tolist(): a list of Python ints, which is what the Series index takes
                for rowindex in (np.flatnonzero(seg_ncols == 8) + start).tolist():
                    self.take_vy95_row(self.lines[rowindex].split())
        elif not self.type_is_known():
            self.note_unknown_type()
        elif self.numpointsexpected > 0:
            # The fit types take one float on each row. A short block takes more numbers from the
            # lines after its last number (see evaluate_fit()).
            for rowoffset in np.flatnonzero((seg_ncols == 1) & ~np.isnan(seg_f0)).tolist():
                self.take_fit_coefficient(float(seg_f0[rowoffset]), start + rowoffset + 1)
        if self.declared_numpoints > 0 and not np.isnan(seg_f0).all():
            self.level_has_rows = True

    def take_tabulated_rows(self, seg_ncols: np.ndarray, seg_f0: np.ndarray, seg_f1: np.ndarray) -> None:
        """Add the two-column rows of a tabulated block (types 20, 21) to the pending points."""
        # finish_tabulated_block() emptied the pending points of a level with rows, so its table is complete
        if not self.lowerlevelname or (self.level_has_rows and not self.pending_energyryd):
            return
        ispoint = (seg_ncols == 2) & ~np.isnan(seg_f0) & ~np.isnan(seg_f1)
        if not ispoint.any():
            return
        x = seg_f0[ispoint]
        if not self.pending_energyryd:
            self.pending_levelname = self.lowerlevelname
            self.pending_numpoints = self.numpointsexpected
            lambda_angstrom = self.edge_lambda_angstrom()
            if lambda_angstrom is None:
                return
            self.thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev
            # for these types the x value is a multiple of the threshold, not an energy
            if abs(x[0] - 1.0) > 0.5:
                log_detail(
                    self.flog,
                    ("phixsdata",),
                    "first table value not near one",
                    f"WARNING: {self.lowerlevelname} cross section type {self.crosssectiontype}: the first value"
                    f" {x[0]:.3f} is not near one, so it can be an energy. E_threshold = {self.thresholdenergyryd:.3f}"
                    " Ry.",
                )
        energyryd = x * self.thresholdenergyryd
        # the order test includes the last point of the block read so far
        allenergy = (
            energyryd if not self.pending_energyryd else np.concatenate(([self.pending_energyryd[-1][-1]], energyryd))
        )
        steps = np.diff(allenergy)
        decreasing = np.flatnonzero(steps < 0)
        if len(decreasing) > 0:
            msg = (
                f"the first column of the photoionisation table for {self.lowerlevelname} decreases"
                f" from energy {allenergy[decreasing[0]]} to {allenergy[decreasing[0] + 1]}"
            )
            raise ValueError(msg)
        duplicates = np.flatnonzero(steps == 0)
        if len(duplicates) > 0:
            if self.duplicate_energy_first is None:
                self.duplicate_energy_first = (self.lowerlevelname, float(allenergy[duplicates[0]]))
            self.duplicate_energy_rows += len(duplicates)
        self.pending_energyryd.append(energyryd)
        self.pending_sigma.append(seg_f1[ispoint])

    def take_vy95_row(self, row: list[str]) -> None:
        """Add one eight-column row of a type 9 block, up to the declared count."""
        if len(self.fitcoefficients) * 8 >= self.declared_numpoints:
            self.extra_fit_rows += 1
            return
        self.fitcoefficients.append(VY95PhixsFitRow(int(row[0]), int(row[1]), *[fortran_float(x) for x in row[2:]]))
        if len(self.fitcoefficients) * 8 == self.declared_numpoints:
            fitrows = list(self.fitcoefficients)
            grid_end = self.fit_grid_end
            self.store_fit(lambda lambda_angstrom: get_vy95_phixstable(lambda_angstrom, fitrows, grid_end=grid_end))

    def store_fit(self, make_table: Callable[[float], np.ndarray]) -> None:
        """Evaluate the fit of the current block at the edge of its level, and store the table.

        The fit types 2, 3, 7, 8 and 9 depend on the edge itself, and not only on the ratio to it.
        CMFGEN evaluates them with the edge of each level (rdphot_gen_v2.f, lines 739-741;
        sub_phot_gen.f). Without J splitting, one name covers the J levels of a term, and their
        edges differ. The function then evaluates such a fit for each level of the name.
        """
        if not self._fit_needs_level_edges():
            lambda_angstrom = self.edge_lambda_angstrom()
            if lambda_angstrom is not None:
                self.store_table(make_table(lambda_angstrom), lambda_angstrom)
            return
        for levelindex in self.levelindices_of_levelnamenoJ.get(self.lowerlevelname, [self.lowerlevelindex]):
            lambda_angstrom = self.edge_lambda_angstrom(levelindex)
            if lambda_angstrom is None:
                continue
            table = make_table(lambda_angstrom)
            self.leveltables[self.filenum][self.lowerlevelname, levelindex] = table
            self.numpointsexpected = len(table)

    def _fit_needs_level_edges(self) -> bool:
        """Whether the fit of the current block needs a table for each level of its name (see store_fit())."""
        return (
            not self.j_splitting_on and self.crosssectiontype in edge_dependent_fit_types and self.lowerlevelindex >= 0
        )

    def _level_has_edge(self) -> bool:
        """Whether store_fit() can make a table, because a level of the current name has an edge above zero."""
        if not self._fit_needs_level_edges():
            return self.edge_lambda_angstrom() is not None
        levelindices = self.levelindices_of_levelnamenoJ.get(self.lowerlevelname, [self.lowerlevelindex])
        # no short circuit, because edge_lambda_angstrom() records each level with no edge
        edges = [self.edge_lambda_angstrom(levelindex) for levelindex in levelindices]
        return any(edge is not None for edge in edges)

    def store_table(self, table: np.ndarray, lambda_angstrom: float) -> None:
        """Keep the evaluated table of the current level, and record its point count and its edge."""
        self.phixstables[self.filenum][self.lowerlevelname] = table
        self.shared_edge_ryd[self.filenum][self.lowerlevelname] = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev
        self.numpointsexpected = len(table)

    def shared_table_at_level_edge(self, filenum: int, levelname: str, levelindex: int) -> np.ndarray | None:
        """Give the table of a name in one file, moved to the edge of one level of that name.

        The reader evaluates a table of a type outside edge_dependent_fit_types at the edge of the
        first level of the name. Such a table depends only on the ratio to the edge. The function
        therefore multiplies the energies by the ratio of the two edges. It gives None for a level
        with no edge.
        """
        table = self.phixstables[filenum][levelname]
        firstlevelindex = self.firstlevelindex_of_levelnamenoJ[levelname]
        edge_ryd = self.shared_edge_ryd[filenum].get(levelname)
        if levelindex == firstlevelindex or edge_ryd is None:
            return table
        lambda_level = self.lambdaangstroms[levelindex]
        if lambda_level == 0.0:
            return None
        # the excitation energy of the target is the same for each level of the name
        level_edge_ryd = (
            edge_ryd
            + (hc_in_ev_angstrom / lambda_level - hc_in_ev_angstrom / self.lambdaangstroms[firstlevelindex]) / ryd_to_ev
        )
        if level_edge_ryd <= 0.0:
            return None
        moved = table.copy()
        moved[:, 0] *= level_edge_ryd / edge_ryd
        return moved

    def take_fit_coefficient(self, value: float, next_row: int) -> None:
        """Add one number of a fit block, and evaluate the fit when the declared count of numbers is complete.

        CMFGEN reads the count of numbers that the block declares, and not the count of the type
        (rdphot_gen_v2.f, line 679). The rows after that count do not belong to the fit.
        FLU/II/tst/phot_data_b declares one number for 2s2_2p4_1Se and gives three rows. next_row
        is the line after the number, where a short block searches for more numbers.
        """
        if len(self.fitcoefficients) >= self.declared_numpoints:
            self.extra_fit_rows += 1
            return
        self.fitcoefficients.append(value)
        if self.crosssectiontype == 0:
            # SUB_PHOT_GEN has no branch for type 0, which thus gives no cross section
            if value != 0.0:
                self._log_block_detail(
                    "type 0 block with a number that is not zero",
                    f"WARNING: {self.lowerlevelname} in {self.photfilename} gives the number {value:g} for cross section"
                    " type 0. CMFGEN gives no cross section for this type, so the level gets no table.",
                )
            return
        if len(self.fitcoefficients) == self.declared_numpoints:
            self.evaluate_fit(next_row)

    def evaluate_fit(self, next_row: int) -> None:
        """Evaluate the fit of the current block from its numbers, as SUB_PHOT_GEN does.

        SUB_PHOT_GEN reads the numbers of a fit from the first number of its block. It does not
        compare the declared count with the count of the type. A block with more numbers thus gives
        the first numbers to the fit. CA/XI/19apr23/phot_data_A declares three numbers for type 3
        for two levels. The type 6 blocks of He I declare eight numbers, and the log does not
        report that usual count. A block with fewer numbers takes the other numbers from the next
        blocks (see _numbers_of_next_blocks()).

        Types 1 and 7 give no cross section if the first number is zero (sub_phot_gen.f, lines
        390-391 and 479-480). Many blocks give only that zero, and they need no other number.
        """
        if self.lowerlevelindex < 0:
            return
        crosssectiontype = self.crosssectiontype
        count = (
            phixs_fit_functions[crosssectiontype][0]
            if crosssectiontype in phixs_fit_functions
            else hydrogenic_fit_number_counts[crosssectiontype]
        )
        numbers = list(self.fitcoefficients[:count])
        declaration = (
            f"{self.lowerlevelname} in {self.photfilename} declares a count of {self.declared_numpoints:d} for cross"
            f" section type {crosssectiontype}, which takes {count} numbers."
        )
        if len(self.fitcoefficients) > count and (crosssectiontype, self.declared_numpoints) != (6, 8):
            log_detail(
                self.flog,
                ("phixsdata",),
                "fit block with more numbers than its type",
                f"WARNING: {declaration} The reader uses the first {count} numbers and ignores the others, as CMFGEN"
                " does.",
            )
        elif len(numbers) < count:
            if (crosssectiontype in {1, 7} and numbers[0] == 0.0) or not self._level_has_edge():
                return
            othernumbers = self._numbers_of_next_blocks(next_row, count - len(numbers), declaration)
            log_detail(
                self.flog,
                ("phixsdata",),
                "fit block with fewer numbers than its type",
                f"WARNING: {declaration} The reader takes the other numbers"
                f" ({', '.join(f'{value:g}' for value in othernumbers)}) from the next blocks of the file, as CMFGEN"
                " does.",
            )
            numbers += othernumbers
        self._store_fit_of_type(numbers)

    def _numbers_of_next_blocks(self, start_row: int, count: int, declaration: str) -> list[float]:
        """Give the first count numbers of the blocks after the line start_row, in the order that CMFGEN stores them.

        RDPHOT_GEN_V2 puts the numbers of all blocks of an ion into one array, in file order
        (rdphot_gen_v2.f, lines 689-692 and 751-758). SUB_PHOT_GEN reads the numbers of a fit at
        the position of its block in that array. A fit block with too few numbers thus takes the
        other numbers from the next blocks. CARB/II/19apr23/phot_data_B gives 2s_2p(3Po)3p_2Pe
        one number, 1.0, for type 1. The next two blocks each give 0.0, so the fit is 1.0 Mb x (edge / nu).

        For each block, this function does what RDPHOT_GEN_V2 does (lines 626-679). It finds the
        next "Configuration name" line and the next "Type of cross-section" line. It reads the
        count from the line after the type line, and then that count of numbers.

        The function stops the run at a table (type 20 and above). CMFGEN can smooth a table as it
        reads it, and that changes the numbers. It also stops the run at the end of the file. CMFGEN
        then takes the numbers from the next file of the ion, which this reader does not read here.
        """
        remaining = iter(self.lines.slice(start_row).to_list())

        def next_line() -> str:
            line = next(remaining, None)
            if line is None:
                msg = (
                    f"{declaration} CMFGEN takes the other numbers from the next blocks, but the file ends before them."
                )
                raise ValueError(msg)
            return line

        def convert[T](numbertype: Callable[[str], T], field: str) -> T:
            try:
                return numbertype(field)
            except ValueError:
                msg = (
                    f"{declaration} CMFGEN takes the other numbers from the next blocks, but '{field}' there is not a"
                    " number."
                )
                raise ValueError(msg) from None

        numbers: list[float] = []
        while len(numbers) < count:
            while "Configuration name" not in next_line():
                pass
            while "Type of cross-section" not in (typeline := next_line()):
                pass
            blocktype = convert(int, typeline.split()[0])
            if blocktype >= 20:
                msg = (
                    f"{declaration} CMFGEN takes the other numbers from the next blocks, but the next one is a table"
                    f" of type {blocktype}, which CMFGEN can smooth."
                )
                raise ValueError(msg)
            # a Fortran list-directed read skips blank lines, and it ignores the rest of the line after its numbers
            while not (countfields := next_line().split()):
                pass
            blockcount = convert(int, countfields[0])
            blocknumbers: list[float] = []
            while len(blocknumbers) < blockcount:
                fields = next_line().split()[: blockcount - len(blocknumbers)]
                blocknumbers.extend(convert(fortran_float, field) for field in fields)
            numbers.extend(blocknumbers)
        return numbers[:count]

    def _store_fit_of_type(self, numbers: list[float]) -> None:
        """Evaluate the fit of the current type from its numbers, and store the table."""
        crosssectiontype = self.crosssectiontype
        flog = self.flog

        if crosssectiontype in phixs_fit_functions:
            # types 1, 4, 5, 6 and 7 share one shape: the fit function takes the numbers in file order
            fitfunc = phixs_fit_functions[crosssectiontype][1]
            grid_end = self.fit_grid_end
            self.store_fit(lambda lambda_angstrom: fitfunc(lambda_angstrom, *numbers, grid_end=grid_end))
            return

        # the checks below compare n with the largest n of the hydrogenic tables, which this read sets
        read_hyd_phixsdata()

        if crosssectiontype in {2, 8}:
            # n, l_start and l_end are integers. The fourth number of type 8 is a float.
            n, l_start, l_end = (fortran_nint(value) for value in numbers[:3])
            if n > max_hyd_l_n:
                log_detail(
                    flog,
                    ("phixsdata",),
                    "n above the hydrogenic l tables",
                    f"WARNING: n = {n} is above the largest n of the hydrogenic l tables ({max_hyd_l_n}), so the reader skips the table.",
                )
            elif l_end > n - 1:
                log_detail(
                    flog,
                    ("phixsdata",),
                    "l_end above n - 1",
                    f"WARNING: l_end = {l_end} is greater than n - 1 = {n - 1}, so the reader skips the table.",
                )
            elif l_end < l_start and self._level_has_edge():
                # The loop of SUB_PHOT_GEN over l is then empty. SUL/III gives 3p3_3d_1So the l values 2 and 0,
                # but that level has no edge, so store_fit() below gives it no table.
                log_detail(
                    flog,
                    ("phixsdata",),
                    "l_end below l_start",
                    f"WARNING: l_end = {l_end} of {self.lowerlevelname} in {self.photfilename} is below"
                    f" l_start = {l_start}, so the reader skips the table.",
                )
            elif crosssectiontype == 2:
                self.store_fit(lambda lambda_angstrom: get_hydrogenic_nl_phixstable(lambda_angstrom, n, l_start, l_end))
            else:
                nu_o = numbers[3]
                zion = self.zion
                self.store_fit(
                    lambda lambda_angstrom: get_hydrogenic_nl_phixstable(
                        lambda_angstrom, n, l_start, l_end, nu_o=nu_o, zion=zion
                    )
                )
            return

        # type 3
        scale = numbers[0]
        n = int(numbers[1])  # SUB_PHOT_GEN assigns n to an integer, which cuts off a fraction
        if n > max_hyd_gaunt_n:
            # CMFGEN uses a Gaunt factor of 1 above n = 30 (sub_phot_gen.f)
            log_detail(
                flog,
                ("phixsdata",),
                "n above the hydrogenic Gaunt tables",
                f"n = {n} is above the largest n of the hydrogenic Gaunt tables ({max_hyd_gaunt_n}), so the"
                " table has a Gaunt factor of 1, as in CMFGEN.",
            )

        def scaled_table(lambda_angstrom: float) -> np.ndarray:
            get_table = get_kramers_phixstable if n > max_hyd_gaunt_n else get_hydrogenic_n_phixstable
            phixstable = get_table(lambda_angstrom, n)
            # scale the cross sections but not the energy grid
            phixstable[:, 1] *= scale
            return phixstable

        self.store_fit(scaled_table)


def read_phixs_tables(atomic_number, ion_stage, dfenergy_levels: pl.DataFrame, args, flog) -> PhixsData:
    """Read one ion's CMFGEN photoionisation cross sections, downsampled onto the output grid.

    Returns the cross sections, the threshold energies, and the target configurations with their
    fractions per level, all indexed by zero-based level id. A level with no data keeps None in
    the target list. get_photoiontargetfractions() relies on the None to tell such a level apart
    from a level whose targets all came out zero. The files give fit coefficients and not
    tabulated cross sections for most levels. See phixs_type_labels for the fit types and the
    get_*_phixstable() functions that evaluate them.
    """
    # phixs imports this module for get_hydrogenic_n_phixstable(), so a module-level import
    # of reduce_phixs_tables here would be circular
    from artisatomic.phixs import combine_phixs_routes
    from artisatomic.phixs import PHIXS_TARGET_FRACTION_CUT
    from artisatomic.phixs import reduce_phixs_tables

    levelcount = dfenergy_levels.height

    photfilenames = ions_data[atomic_number, ion_stage].photfilenames
    # CMFGEN numbers the routes by the file suffix A, B, C (rdphot_gen_v2.f line 150), and the
    # reader takes the first file of the list as route 1. Not an assert: an entry out of order
    # gives every level of two files a wrong edge, and the list is written by hand.
    if list(photfilenames) != sorted(photfilenames, key=str.casefold):
        msg = f"The photoionisation files of Z={atomic_number} ion_stage {ion_stage} are not in route order: {photfilenames}"
        raise ValueError(msg)
    if not photfilenames:
        # empty arrays, not zero-filled ones: read_ion_data() reads an empty cross section array
        # as "no data" and applies the hydrogenic estimate. A zero-filled array would pass as data.
        log_comment(flog, ("phixsdata",), "CMFGEN has no photoionisation file for this ion.")
        return PhixsData(np.empty((0, args.nphixspoints)), np.empty(0), targetconfigs=[None] * levelcount)
    log_source(flog, ("phixsdata",), "the cross sections", description)

    # the type 2, 3 and 8 fits interpolate the hydrogenic tables
    read_hyd_phixsdata()

    # pulled out of the frame once: the loops below index these per level, per cross section table
    levelnames: list[str] = dfenergy_levels["levelname"].to_list()
    lambdaangstroms: list[float] = dfenergy_levels["lambdaangstrom"].to_list()

    # first level index of each name, with and without the [J] suffix. The reader matches tables to
    # levels by name, and a rescan of the level list per table would be O(levels x tables).
    firstlevelindex_of_levelname: dict[str, int] = {}
    firstlevelindex_of_levelnamenoJ: dict[str, int] = {}
    for levelindex, levelname in enumerate(levelnames):
        firstlevelindex_of_levelname.setdefault(levelname, levelindex)
        firstlevelindex_of_levelnamenoJ.setdefault(levelname.split("[")[0], levelindex)

    # zero rows stay for the levels that get no table. Their target entry stays None, which marks
    # them as levels with no photoionisation data.
    photoionization_crosssections = np.zeros((levelcount, args.nphixspoints))
    photoionization_thresholds_ev = np.full(levelcount, np.nan)
    # None means "no photoionisation data for this level". get_photoiontargetfractions() relies
    # on that, so do not initialise this to empty lists.
    photoionization_targetconfig_fractions: list[list[tuple[str, float]] | None] = [None] * levelcount

    # The last point that the downsample reads. In classic mode, the last value is the average up
    # to the point after it. In linear mode, the recombination integral ends at the last point.
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    fit_grid_end = float(xgrid[-1] if args.phixsinterpolation == "classic" else xgrid[-2])

    reader = PhotFileReader(
        atomic_number,
        ion_stage,
        len(photfilenames),
        lambdaangstroms,
        firstlevelindex_of_levelname,
        firstlevelindex_of_levelnamenoJ,
        flog,
        levelnames=levelnames,
        fit_grid_end=fit_grid_end,
    )
    # the sum of the reduced tables of the routes of each level, and the fraction of each target
    reduced_phixs_dict: dict[str, np.ndarray] = {}
    phixs_targetconfigfractions_of_levelname: dict[str, list[tuple[str, float]]] = {}
    num_levelnames_with_zero_crosssection = 0

    for filenum, photfilename in enumerate(photfilenames):
        filename = Path(
            hillier_ion_folder(atomic_number, ion_stage), ions_data[atomic_number, ion_stage].folder, photfilename
        )

        log_comment(
            flog, ("phixsdata",), f"The cross sections come from {path_in_data_folder(filename, hillier_folder)}."
        )
        reader.read_file(filenum, filename, photfilename)

    # The downsample weights each bin with the absolute frequency, so a reduced table applies only at the edge
    # of its downsample. Without J splitting, one name covers the J levels of a term. Such a name gives each
    # of its levels its own routes in two cases. In the first case, a file has a table for each level (see
    # PhotFileReader.store_fit()). In the second case, the levels have different edges.
    names_by_level = {name for leveltables in reader.leveltables for name, _ in leveltables}
    if not reader.j_splitting_on:
        names_by_level.update(
            name
            for name, levelindices in reader.levelindices_of_levelnamenoJ.items()
            if len({lambdaangstroms[levelindex] for levelindex in levelindices}) > 1
        )

    # every route of each name: (file number, reduced table)
    routes_of_levelname: defaultdict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    # Every route of the levels of a name in names_by_level. The key is the name and Lam(A) of the level. The
    # levels of a name with one Lam(A) have one edge in each file, so they share one downsample.
    routes_of_edge: defaultdict[tuple[str, float], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for filenum, photfilename in enumerate(photfilenames):
        tables: dict[str | tuple[str, float], np.ndarray] = {
            (lowerlevelname, lambdaangstroms[levelindex]): table
            for (lowerlevelname, levelindex), table in reader.leveltables[filenum].items()
        }
        for lowerlevelname, tablein in reader.phixstables[filenum].items():
            if len(tablein) == 0 or tablein[0][0] == 0.0:
                # the worker gives such a table an all-zero reduced table, which is a closed route
                continue
            if lowerlevelname not in names_by_level:
                tables[lowerlevelname] = tablein
                continue
            for levelindex in reader.levelindices_of_levelnamenoJ[lowerlevelname]:
                moved = reader.shared_table_at_level_edge(filenum, lowerlevelname, levelindex)
                if moved is not None:
                    tables[lowerlevelname, lambdaangstroms[levelindex]] = moved
        reduced_tables = reduce_phixs_tables(
            tables,
            args.optimaltemperature,
            args.nphixspoints,
            args.phixsnuincrement,
            interpolation=args.phixsinterpolation,
            label=f"{ion_label(atomic_number, ion_stage)} {photfilename}",
        )
        for key, reduced_phixstable in reduced_tables.items():
            if isinstance(key, str):
                routes_of_levelname[key].append((filenum, reduced_phixstable))
            else:
                routes_of_edge[key].append((filenum, reduced_phixstable))

    def combine_routes(
        label: str, routes: list[tuple[int, np.ndarray]]
    ) -> tuple[np.ndarray, list[tuple[str, float]]] | None:
        """Combine the routes of one level or one name, and log them. Give None for a table that is zero everywhere."""
        combined = combine_phixs_routes([(reader.phixstargets[filenum], reduced) for filenum, reduced in routes])
        if not combined.fractions:
            log_and_print(flog, f"WARNING: every cross section point of {label} is zero, so its levels get no table.")
            return None
        if len(combined.factors) > 1:
            factortext = ", ".join(f"{target}: {factor:.4e} Mb" for target, factor in combined.factors)
            log_detail(
                flog,
                ("phixsdata",),
                "level with more than one route",
                f"{label} has a cross section table in {len(combined.factors)} photoionisation files."
                f" The sums of the reduced tables are {factortext}.",
            )
            # a kind of its own, so that the comment block shows a dropped target also when the
            # first level with more than one route drops none
            for target, _ in combined.dropped:
                log_detail(
                    flog,
                    ("phixsdata",),
                    "target removed by the cut",
                    f"The output drops the target {target} of {label}. Its sum is at most"
                    f" {PHIXS_TARGET_FRACTION_CUT:.0%} of the total. Another target has a larger sum.",
                )
        return combined.table, combined.fractions

    # Every ion with more than one photoionisation file has one file per final state of the upper
    # ion. A level is usually present in all of them, so a second table for a level is the normal
    # multi-target case and not an error. A route whose reduced table is zero on every output point
    # gives no output table, whatever its raw table holds. A type 8 fit does that when its offset
    # edge nu_edge + nu_o lies above the grid that reduce_phixs_tables() samples.
    for lowerlevelname, routes in routes_of_levelname.items():
        result = combine_routes(lowerlevelname, routes)
        if result is None:
            num_levelnames_with_zero_crosssection += 1
            continue
        reduced_phixs_dict[lowerlevelname], phixs_targetconfigfractions_of_levelname[lowerlevelname] = result

    reduced_phixs_of_levelid: dict[int, tuple[np.ndarray, list[tuple[str, float]]]] = {}
    for lowerlevelname in sorted(names_by_level):
        for levelindex in reader.levelindices_of_levelnamenoJ[lowerlevelname]:
            routes = routes_of_edge.get((lowerlevelname, lambdaangstroms[levelindex]))
            if routes is None:
                continue
            result = combine_routes(levelnames[levelindex], routes)
            if result is None:
                num_levelnames_with_zero_crosssection += 1
            else:
                reduced_phixs_of_levelid[levelindex] = result

    # one summary for the ion, not one per photoionisation file. The counts below accumulate
    # over every file, so a log inside that loop repeated them with partial totals.
    for crosssectiontype in sorted(reader.phixs_type_levels.keys()):
        # .get(): the branch below fires for exactly the types that this parser does not handle.
        # Those are the types least likely to have a label, so an index lookup would fail in the
        # report.
        typelabel = phixs_type_labels.get(crosssectiontype, "unrecognised cross section type")
        if crosssectiontype in reader.unknown_phixs_types:
            log_comment(
                flog,
                ("phixsdata",),
                f"WARNING: {len(reader.phixs_type_levels[crosssectiontype])} level names have tables of the cross"
                f" section type {crosssectiontype}, which the reader does not evaluate: {typelabel}.",
            )
        else:
            log_comment(
                flog,
                ("phixsdata",),
                f"{len(reader.phixs_type_levels[crosssectiontype])} level names have tables of the cross section type"
                f" {crosssectiontype}: {typelabel}.",
            )

    if num_levelnames_with_zero_crosssection > 0:
        log_comment(
            flog,
            ("phixsdata",),
            f"WARNING: {num_levelnames_with_zero_crosssection} cross section tables are zero everywhere on the output"
            " energy grid. The levels of those tables get no photoionisation.",
        )

    # map the non-J-split cross sections onto J-split levels. A table matches every level that
    # shares the configuration, so index the level list by match name once and do not rescan it.
    levelindices_of_matchname: defaultdict[str, list[int]] = defaultdict(list)
    for levelindex, levelname in enumerate(levelnames):
        levelindices_of_matchname[levelname if reader.j_splitting_on else levelname.split("[")[0]].append(levelindex)

    # CMFGEN stops for a level of its model atom with no block (rdphot_gen_v2.f, lines 732-737)
    names_in_files = set().union(*reader.phixs_type_levels.values())
    levelnames_with_no_block = [
        levelnames[levelindex]
        for matchname, levelindices in levelindices_of_matchname.items()
        if matchname not in names_in_files
        for levelindex in levelindices
    ]
    if levelnames_with_no_block:
        count = len(levelnames_with_no_block)
        log_comment(
            flog,
            ("phixsdata",),
            f"WARNING: {count_text(count, 'level')} {'has' if count == 1 else 'have'} no block in a photoionisation"
            f" file, so {'it gets' if count == 1 else 'they get'} no table. The first is {levelnames_with_no_block[0]}.",
        )

    for lowerlevelname_a, phixstable in reduced_phixs_dict.items():
        for levelindex in levelindices_of_matchname[lowerlevelname_a]:
            photoionization_crosssections[levelindex] = phixstable
            # .get() and not __getitem__, because the dict is a defaultdict: __getitem__ would
            # add an entry for a name that the loop above did not reach. Every name of
            # reduced_phixs_dict has an entry, so the value is a list here. None stays the mark
            # of a level with no photoionisation data at all.
            photoionization_targetconfig_fractions[levelindex] = phixs_targetconfigfractions_of_levelname.get(
                lowerlevelname_a
            )
            # The threshold stays NaN. fill_missing_phixs_thresholds() in output.py gives the edge to
            # the first target from the ionisation energy and the level energies, as the file comment
            # says. Lam(A) gave the edge to the ground level of the upper ion, and for a level above
            # the limit its distance above the limit.

    for levelindex, (phixstable, fractions) in reduced_phixs_of_levelid.items():
        photoionization_crosssections[levelindex] = phixstable
        photoionization_targetconfig_fractions[levelindex] = fractions

    # The zero-filled array is not empty, so read_ion_data() gives no hydrogenic estimate. The
    # phixsdata comments above go nowhere, because phixsdata_v2.txt gets no block for this ion.
    if all(fractions is None for fractions in photoionization_targetconfig_fractions):
        num_unknown_type = sum(len(reader.phixs_type_levels[typenum]) for typenum in reader.unknown_phixs_types)
        num_no_block = len(levelnames_with_no_block)
        log_comment(
            flog,
            ("adata",),
            "WARNING: This ion has no photoionisation table. The CMFGEN photoionisation files give no table for a"
            " level of this ion."
            f" {count_text(num_levelnames_with_zero_crosssection, 'cross section table')}"
            f" {'is' if num_levelnames_with_zero_crosssection == 1 else 'are'} zero everywhere on the output energy"
            " grid."
            f" {count_text(num_unknown_type, 'level name')} {'has' if num_unknown_type == 1 else 'have'} a cross"
            " section type that the reader does not evaluate."
            f" {count_text(num_no_block, 'level')} {'has' if num_no_block == 1 else 'have'} no block in a"
            " photoionisation file.",
        )

    return PhixsData(
        photoionization_crosssections,
        photoionization_thresholds_ev,
        targetconfigs=photoionization_targetconfig_fractions,
    )


def get_seaton_phixstable(lambda_angstrom, sigmat, beta, s, nu_o=None, *, grid_end: float = 0.0):
    """Evaluate a Seaton formula fit (CMFGEN cross section type 1, or type 7 with nu_o).

    Returns (energy in Rydberg, cross section in Megabarns) pairs. With nu_o the edge has an
    offset, so the cross section is zero below the offset edge. The table then has two rows at
    that edge, which give the step from zero to sigmat.
    """
    thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev

    energy_div_threshold = fit_energy_grid(grid_end)

    if nu_o is None:
        threshold_div_energy = energy_div_threshold**-1
        crosssection = sigmat * (beta + (1 - beta) * threshold_div_energy) * (threshold_div_energy**s)
    else:
        # type 7
        # CMFGEN adds the offset to the ionisation edge and not to the frequency (sub_phot_gen.f,
        # bug fix of 7 Oct 2015)

        threshold_energy_ev = hc_in_ev_angstrom / lambda_angstrom
        offset_threshold_div_energy = (energy_div_threshold**-1) * (
            1 + (nu_o * 1e15 * h_in_ev_seconds) / threshold_energy_ev
        )

        # the cross section is zero below the offset edge, and CMFGEN gives the fit at the edge
        # itself (IF(RU .LE. 1.0D0)). np.where evaluates both arms, which is safe here: the ratio
        # is positive everywhere, so the arm that np.where discards raises no domain error.
        crosssection = np.where(
            offset_threshold_div_energy <= 1.0,
            sigmat * (beta + (1 - beta) * offset_threshold_div_energy) * offset_threshold_div_energy**s,
            0.0,
        )

        # The offset edge falls between two points of the grid. Two rows at the edge give the step
        # of CMFGEN (zero below, sigmat at the edge). Without them the downsample joins the zero
        # point and the first open point with a ramp.
        phixstable = np.column_stack([energy_div_threshold * thresholdenergyryd, crosssection])
        # the count of the grid points below the edge. The ratio decreases along the grid.
        firstopen = int(np.count_nonzero(offset_threshold_div_energy > 1.0))
        if 0 < firstopen < len(phixstable):
            # the limits keep the energy column in order if the rounding puts the edge past a grid point
            edge_ryd = float(
                np.clip(
                    (threshold_energy_ev + nu_o * 1e15 * h_in_ev_seconds) / ryd_to_ev,
                    phixstable[firstopen - 1, 0],
                    phixstable[firstopen, 0],
                )
            )
            return np.insert(phixstable, firstopen, [[edge_ryd, 0.0], [edge_ryd, sigmat]], axis=0)
        return phixstable

    return np.column_stack([energy_div_threshold * thresholdenergyryd, crosssection])


# Each interval of the U grid of a CMFGEN hydrogenic table becomes this count of intervals of equal
# ratio. The points of the CMFGEN tables are 10% apart. The downsample joins the points of a table
# with straight lines, and CMFGEN interpolates in log10(U) (sub_phot_gen.f). In the middle of a
# table interval, such a line is 1.4% above a cross section near nu^-3. With 10 intervals for each
# table interval, the line is 1.4e-4 above it. A steeper table has a larger difference. The
# largest is 1.2%, far above the threshold of (n, l) = (30, 29), where the table falls as nu^-32.
hydrogenic_subintervals_per_interval = 10


def interpolate_on_refined_grid(table_values: np.ndarray, *, log_values: bool) -> np.ndarray:
    """Give the values of a hydrogenic table on the refined grid.

    Between two table points the result is linear in the table index, and thus in log10(U). With
    log_values, the function interpolates log10 of the values, and the table points keep their exact values.
    """
    table_point_count = len(table_values)
    # the table index of each point of the refined grid. A point between two table points has a fraction
    table_indices = np.linspace(
        0.0, table_point_count - 1, (table_point_count - 1) * hydrogenic_subintervals_per_interval + 1
    )
    if not log_values:
        return np.interp(table_indices, np.arange(table_point_count), table_values)
    refined_values = 10 ** np.interp(table_indices, np.arange(table_point_count), np.log10(table_values))
    refined_values[::hydrogenic_subintervals_per_interval] = table_values
    return refined_values


def refined_u_grid(table_u_grid: np.ndarray) -> np.ndarray:
    """Give the refined U grid of a hydrogenic table. The points of each table interval have an equal ratio."""
    return interpolate_on_refined_grid(table_u_grid, log_values=True)


# test: for n = 5, l_start = 4, l_end = 4 (2s2_5g_2Ge level of C II)
# 2.18 eV threshold cross section is near 4.37072813 Mb, as expected
@cache
def get_hydrogenic_sigma_summed_over_l(n: int, l_start: int, l_end: int) -> np.ndarray:
    """Sum of (2l + 1) * sigma(n, l) over l_start <= l <= l_end, on the refined U grid.

    CMFGEN interpolates log10(sigma(n, l)) of each l linearly in log10(U), and then adds the l
    values (sub_phot_gen.f). The function does the same for the points between two table points.

    Depends only on the quantum numbers, not on the level, so cache it: the callers below run
    once per level per ion.
    """
    sigma_of_each_l = []
    for l in range(l_start, l_end + 1):
        if not np.array_equal(hyd_phixs_energygrid_ryd[n, l], hyd_phixs_energygrid_ryd[n, l_start]):
            msg = f"The hydrogenic energy grids of (n, l) = ({n}, {l}) and ({n}, {l_start}) differ"
            raise ValueError(msg)
        sigma_of_each_l.append((2 * l + 1) * interpolate_on_refined_grid(hyd_phixs[n, l], log_values=True))

    if not sigma_of_each_l:
        msg = f"The range of l from {l_start} to {l_end} of n = {n} is empty"
        raise ValueError(msg)
    return reduce(np.add, sigma_of_each_l)


def get_hydrogenic_nl_phixstable(lambda_angstrom, n, l_start, l_end, nu_o=None, zion=None):
    """Hydrogenic split-l cross section table (CMFGEN cross section types 2 and 8).

    With nu_o given this is type 8 ("modified hydrogenic split l"). There the cross section is
    zero below an offset edge nu_edge + nu_o. The code reads the tabulated hydrogenic cross
    section at U = nu / (nu_edge + nu_o) instead of nu / nu_edge. Type 8 needs the ion charge
    zion, because CMFGEN scales it by 1 / zion**2 and not by the (n_eff / (n * zion))**2 of
    type 2.

    See SUB_PHOT_GEN in CMFGEN's newsubs/sub_phot_gen.f.
    """
    if l_start < 0 or l_end > n - 1:
        msg = f"The l range {l_start} to {l_end} of a hydrogenic cross section is not in 0 to {n - 1} for n = {n}"
        raise ValueError(msg)
    energygrid = hyd_phixs_energygrid_ryd[n, l_start]

    thresholdenergyev = hc_in_ev_angstrom / lambda_angstrom
    thresholdenergyryd = thresholdenergyev / ryd_to_ev

    # the U values of the hydrogenic tables, with the points between them (see hydrogenic_subintervals_per_interval)
    u_refined = refined_u_grid(energygrid / energygrid[0])
    phixstable = np.empty((len(u_refined), 2))

    arr_sigma_summed_over_l = get_hydrogenic_sigma_summed_over_l(n, l_start, l_end)

    l_degeneracy = (l_end - l_start + 1) * (l_end + l_start + 1)  # == sum of (2l + 1) from l_start to l_end

    # the position and the two rows of the step at the offset edge of type 8
    steprows: tuple[int, list[list[float]]] | None = None
    if nu_o is None:
        # type 2: the output energies are the points of the refined U grid
        # 1 / thresholdenergyryd / n**2 is CMFGEN's (NEF / (n * ZION))**2
        scale_factor = 1 / thresholdenergyryd / (n**2) / l_degeneracy
        arr_sigma = arr_sigma_summed_over_l * scale_factor
    else:
        if zion is None:
            msg = "An offset (type 8) hydrogenic cross section needs the ion charge"
            raise ValueError(msg)
        # type 8: CMFGEN ignores the n_eff correction and uses 1 / zion**2 (see sub_phot_gen.f)
        scale_factor = 1 / (zion**2) / l_degeneracy
        e_o_ev = nu_o * 1e15 * h_in_ev_seconds
        # energy / (E_o + E_threshold), i.e. U measured from the offset edge and not from the true edge
        u_offset = thresholdenergyev * u_refined / (e_o_ev + thresholdenergyev)

        # CMFGEN interpolates log10(cross section) of each l linearly in log10(U), and then adds the
        # l values. The points of the refined grid hold those sums. Between two such points, the code
        # interpolates log10 of the sum, which differs from the CMFGEN value by less than 1e-5.
        # u_offset <= u_refined for e_o_ev >= 0, so the interpolation never extrapolates past the table end.
        with np.errstate(divide="ignore"):
            log_sigma = np.log10(arr_sigma_summed_over_l)
        arr_sigma = 10 ** np.interp(np.log10(u_offset), np.log10(u_refined), log_sigma) * scale_factor

        # the cross section is zero below the offset edge
        arr_sigma[u_offset < 1.0] = 0.0

        # The offset edge falls between two points of the U grid. Two rows at the edge give the step
        # of CMFGEN (zero below, the value at U = 1 above). Without them the downsample joins the
        # zero point and the full point with a ramp over one step.
        firstopen = int(np.searchsorted(u_offset, 1.0, side="left"))
        if 0 < firstopen < len(u_offset):
            edge_ryd = (e_o_ev + thresholdenergyev) / ryd_to_ev
            steprows = (firstopen, [[edge_ryd, 0.0], [edge_ryd, 10 ** log_sigma[0] * scale_factor]])

    phixstable[:, 0] = u_refined * thresholdenergyryd
    phixstable[:, 1] = arr_sigma

    return phixstable if steprows is None else np.insert(phixstable, steprows[0], steprows[1], axis=0)


def hyd_gaunt_filename() -> str:
    """Path of the CMFGEN file of the bound-free Gaunt factors of hydrogen, for each n."""
    return hillier_ion_folder(1, 1) + "/5dec96/gbf_n_data.dat"


# test: hydrogen n = 1: 13.606 eV threshold cross section is near 6.3029 Mb
# test: hydrogen n = 5: 2.72 eV threshold cross section is near 37.0 Mb. The source of this value is unknown.
# gives nearly the same threshold value as get_hydrogenic_nl_phixstable(lambda_angstrom, n, 0, n - 1),
# on a different grid
def get_hydrogenic_n_phixstable(lambda_angstrom, n):
    """Evaluate a hydrogenic cross section for a whole shell (CMFGEN type 3), all l of one n.

    Returns (energy in Rydberg, cross section in Megabarns) pairs. The Kramers scale factor
    already holds the effective charge. The type 3 caller applies the scale coefficient of the
    file only.
    """
    read_hyd_phixsdata()
    if n < 1 or n > max_hyd_gaunt_n:
        # a bare KeyError on the module dict would name neither the table nor its range
        msg = f"The hydrogenic tables cover n = 1 to {max_hyd_gaunt_n}, not n = {n}"
        raise ValueError(msg)
    energygrid = np.asarray(hyd_gaunt_energygrid_ryd[n])

    thresholdenergyev = hc_in_ev_angstrom / lambda_angstrom
    thresholdenergyryd = thresholdenergyev / ryd_to_ev

    scale_factor = 7.91 / thresholdenergyryd / n

    # CMFGEN interpolates the Gaunt factor linearly in log10(U), and the factor U^-3 is exact
    # (sub_phot_gen.f). The points between two table points get the same values.
    energydivthreshold = refined_u_grid(energygrid / energygrid[0])
    gauntfactor = interpolate_on_refined_grid(np.asarray(hyd_gaunt_factor[n]), log_values=False)

    crosssection = scale_factor * gauntfactor / energydivthreshold**3

    return np.column_stack([energydivthreshold * thresholdenergyryd, crosssection])


def get_kramers_phixstable(lambda_angstrom, n):
    """Evaluate the Kramers cross section of a whole shell with a Gaunt factor of 1.

    CMFGEN does this for a type 3 table with n above 30 (sub_phot_gen.f), where the Gaunt tables
    end. The energy grid is the ratio grid of the largest n of the tables. Returns (energy in
    Rydberg, cross section in Megabarns) pairs.
    """
    read_hyd_phixsdata()
    energygrid = np.asarray(hyd_gaunt_energygrid_ryd[max_hyd_gaunt_n])
    thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev
    energydivthreshold = refined_u_grid(energygrid / energygrid[0])
    crosssection = 7.91 / thresholdenergyryd / n / energydivthreshold**3
    return np.column_stack([energydivthreshold * thresholdenergyryd, crosssection])


def get_opproject_phixstable(lambda_angstrom, a, b, c, d, e, *, grid_end: float = 0.0):
    """Evaluate an Opacity Project fit of Peach, Saraph and Seaton (CMFGEN type 5).

    Returns (energy in Rydberg, cross section in Megabarns) pairs. The reference is Peach, G.,
    Saraph, H. E., Seaton, M. J. (1988), J. Phys. B, 21, 3669-3683, doi:10.1088/0953-4075/21/22/006.
    """
    thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev

    energydivthreshold = fit_energy_grid(grid_end)
    u = energydivthreshold

    x = np.log10(np.minimum(u, e))

    crosssection = 10 ** (a + x * (b + x * (c + x * d)))
    # above the break the fit continues with a 1/u^2 tail
    crosssection = np.where(u > e, crosssection * (e / u) ** 2, crosssection)

    return np.column_stack([energydivthreshold * thresholdenergyryd, crosssection])


def get_leibowitz_phixstable(lambda_angstrom, a, b, c, d, e, f, *, grid_end: float = 0.0):
    """Evaluate the C IV fit of Leibowitz (CMFGEN type 4), a polynomial in E_threshold / E.

    Returns (energy in Rydberg, cross section in Megabarns) pairs. raw_subphot.f lines 187-193
    evaluate the same polynomial. CMFGEN writes it for the s and p states of C IV only. The
    reference is Leibowitz, E. M. (1972), JQSRT, 12, 299-306, doi:10.1016/0022-4073(72)90048-9. A
    negative value of the polynomial becomes zero, because a cross section cannot be negative.
    """
    thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev

    energydivthreshold = fit_energy_grid(grid_end)
    ru = 1.0 / energydivthreshold

    crosssection = np.maximum(a + ru * (b + ru * (c + ru * (d + ru * (e + ru * f)))), 0.0)

    return np.column_stack([energydivthreshold * thresholdenergyryd, crosssection])


# only applies to helium. CMFGEN's HEI_PHOT_OPAC is the source of the fit (raw_subphot.f line 217).
# The He I files give an eighth number, which the fit does not use.
def get_hummer_phixstable(lambda_angstrom, a, b, c, d, e, f, g, *, grid_end: float = 0.0):
    """Evaluate Hummer's fit to the He I opacity cross sections (CMFGEN type 6).

    Returns (energy in Rydberg, cross section in Megabarns) pairs. A cubic in log10(E/E_th)
    below the break at e, a straight line above it.
    """
    thresholdenergyryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev

    energydivthreshold = fit_energy_grid(grid_end)

    x = np.log10(energydivthreshold)

    crosssection = np.where(x < e, 10 ** (((d * x + c) * x + b) * x + a), 10 ** (f + g * x))

    return np.column_stack([energydivthreshold * thresholdenergyryd, crosssection])


# the cross section types whose data rows are single floats that the reader collects into
# fitcoefficients: {crosssectiontype: (coefficient count, fit function)}.
# PhotFileReader._store_fit_of_type() dispatches on this.
phixs_fit_functions = {
    1: (3, get_seaton_phixstable),
    4: (6, get_leibowitz_phixstable),
    5: (5, get_opproject_phixstable),
    6: (7, get_hummer_phixstable),
    7: (4, get_seaton_phixstable),
}

# the count of numbers that each hydrogenic fit type takes. Type 2 takes n, l_start and l_end.
# Type 3 takes a scale and n. Type 8 takes the three numbers of type 2 and an offset frequency.
hydrogenic_fit_number_counts = {2: 3, 3: 2, 8: 4}


def get_vy95_phixstable(lambda_angstrom, fitcoefficients, *, grid_end: float = 0.0):
    """Verner & Yakovlev (1995) multi-shell ground-state fits (CMFGEN cross section type 9).

    The reference is Verner, D. A., Yakovlev, D. G. (1995), A&AS, 109, 125-133, bibcode
    1995A&AS..109..125V. Each shell contributes only above its own threshold E_th, and the code
    evaluates the fit at the actual photon energy. See the type-9 branch of SUB_PHOT_GEN in CMFGEN's
    newsubs/sub_phot_gen.f. There U = FREQ / CROSS_A(LMIN+3) / EV_TO_HZ is the photon energy in
    eV divided by E_0. Each shell after the first contributes only where
    FREQ >= EV_TO_HZ * E_th_eV.
    """
    energy_ev = fit_energy_grid(grid_end) * (hc_in_ev_angstrom / lambda_angstrom)
    # The threshold of an inner shell falls between two points of the grid. Two rows at the threshold give the
    # step of CMFGEN: the first row is without the shell, and the second row is with it. Without them the
    # downsample joins the two grid points with a ramp. The grid has each energy one time, so only the first
    # row of a step has the energy of the next row.
    shell_edges_ev = np.unique([p.E_th_eV for p in fitcoefficients[1:] if energy_ev[0] < p.E_th_eV <= energy_ev[-1]])
    energy_ev = np.sort(np.concatenate((np.union1d(energy_ev, shell_edges_ev), shell_edges_ev)))
    below_step = np.append(energy_ev[:-1] == energy_ev[1:], False)

    crosssection = np.zeros(len(energy_ev))
    for shellnum, params in enumerate(fitcoefficients):
        y = energy_ev / params.E_0
        P = params.P
        Q = 5.5 + params.l - 0.5 * params.P
        y_a = params.y_a
        y_w = params.y_w
        shellcrosssection = params.sigma_0 * ((y - 1) ** 2 + y_w**2) * (y**-Q) * ((1 + np.sqrt(y / y_a)) ** -P)
        # the first shell starts at the level's own ionisation edge, later (inner) shells
        # only contribute above their own threshold
        if shellnum > 0:
            closed = (energy_ev < params.E_th_eV) | ((energy_ev == params.E_th_eV) & below_step)
            shellcrosssection = np.where(closed, 0.0, shellcrosssection)
        crosssection += shellcrosssection

    return np.column_stack([energy_ev / ryd_to_ev, crosssection])


valence_orbital_regex = re.compile(rf"(?<!\d)(\d+)([{lchars_lower}])")


def get_level_valence_n(levelname: str) -> int | None:
    """Principal quantum number of the valence electron, read from a CMFGEN level name.

    The last orbital of the configuration is the valence one: '2s2_2p3(4So)3p_5Pe[1]' gives 3,
    '3d5(4D)4po[3]' gives 4, and a merged shell such as '2s2_18w_2W' gives 18. Returns None for a
    name with no readable orbital ('1___', '8SNG'). The caller, match_hydrogenic_phixs(), then
    gives the level no estimate and writes a warning to the log file.

    An orbital is digits and a lower-case orbital letter. A term is an upper-case letter with an
    optional seniority digit and parity letter ('2D2e'). 'e' is not an orbital letter, but 'o' is.
    A digit and an 'o' that follow an upper-case letter are therefore not an orbital. Each other
    orbital can follow a term letter: '4s5P5s_6Pe' of Co I has the valence orbital 5s.

    Some names put two orbitals together with no separator. The digits of the second orbital
    then start with the electron count of the first. '3p63d2De[3/2]' of Fe VIII is 3p6 3d, and
    '3s2_3p510s_3Po' of Ca III is 3p5 10s. The function reads a count only where all of these
    conditions are true:

    - The count is 2 or more. A name gives no count of 1, so '2s11s3Se' of C III is 2s 11s.
    - The count fits the first orbital.
    - The n that remains is above the l of the second orbital.
    - That n is not below the n of the first orbital.

    100 of the 107469 names of the CMFGEN data need this rule (Ca III, Fe I and Fe VIII).
    """
    n: int | None = None
    previous_end = -1
    previous_n = 0
    previous_l = -1
    configuration = levelname.split("[", maxsplit=1)[0]
    for orbital in valence_orbital_regex.finditer(configuration):
        if orbital[2] == "o" and configuration[: orbital.start()][-1:].isupper():
            continue
        digits = orbital[1]
        l = lchars_lower.index(orbital[2])
        follows_an_orbital = orbital.start() == previous_end
        n = int(digits)
        if follows_an_orbital:
            # a count of two digits first: '3d104s' is 3d10 4s
            for countlength in (2, 1):
                count, n_text = digits[:countlength], digits[countlength:]
                if (
                    n_text
                    and n_text[0] != "0"
                    and 2 <= int(count) <= subshell_capacity(previous_l)
                    and l < int(n_text)
                    and int(n_text) >= previous_n
                ):
                    n = int(n_text)
                    break
        previous_end, previous_n, previous_l = orbital.end(), n, l
    return n


# The ions with no collision data file in ions_data, although CMFGEN has such a file. The file holds the
# values of the isoelectronic ion that this table names.
coldata_of_other_ion = {(9, 2): "Ne III", (9, 3): "Ne IV"}

# The collision data files whose temperature header gives log10(T/K), and not T/1e4 K. CMFGEN reads
# them as T/1e4 K also (gen_omega_rd_v2.f). Ne V, Na VI, Mg VII, Al VI and Al VIII give 3.0 to 5.0.
# Mg VIII gives log10 of 100 K to 50000 K times 49 (the square of the ion charge).
coldata_log10_temperature_ions = frozenset({(10, 5), (11, 6), (12, 7), (12, 8), (13, 6), (13, 8)})

# The collision data files that write a value of 10 or more as a tens digit and the rest ('1  1.539').
# In a different file, a plain digit in a row with extra values is a value of its own.
coldata_split_tens_digit_ions = frozenset({(15, 2)})

# The collision data files whose declared count is out of date, so the reader takes each of their lines.
# CMFGEN takes only the declared count of lines (gen_omega_rd_v2.f). The C I file declares 3 transitions
# and has 7 lines. Its older versions (CARB/I/12dec04) have 4 lines and declare 3 also.
coldata_wrong_count_ions = frozenset({(6, 1)})


def is_fortran_number(token: str) -> bool:
    """Whether fortran_float() reads the token, so that a value such as 6.01-04 is a value and not a name."""
    try:
        fortran_float(token)
    except ValueError:
        return False
    return True


def split_coldata_row(row: list[str]) -> tuple[str, str, list[str]]:
    """Split a row of a CMFGEN collision data file into the two level names and the values.

    The names come first and the values after them, as CMFGEN reads a row (gen_omega_rd_v2.f).
    The first value is the first token after the first token that is a number. A row can have more
    values than the header declares: the P II file writes a value of 10 or more as two tokens
    ('1  1.539'). For the ions of coldata_split_tens_digit_ions, join_split_tens_digits() joins the two
    tokens of such a value. For a row with other extra values, the caller takes the first values.
    """
    firstvalue = next((index for index, token in enumerate(row) if index > 0 and is_fortran_number(token)), len(row))
    namefromnameto = "".join(row[:firstvalue])
    if "-" in namefromnameto:
        namefrom, nameto = map(str.strip, namefromnameto.split("-"))
    else:
        # Assume there is just a space between them (as is the case in Ni XIV)
        namefrom, nameto = row[:2]
    return namefrom, nameto, row[firstvalue:]


tens_digit_regex = re.compile(r"[1-9]")
value_below_ten_regex = re.compile(r"[0-9]\.[0-9]+")


def join_split_tens_digits(values: list[str]) -> list[str]:
    """Join each value of a collision row that the file gives as a tens digit and the rest of the number.

    PHOS/II/19apr23/col_data writes 11.539 as '1  1.539' and 30.998 as '3  0.998'. A split at
    white space gives two tokens for such a value. A plain token from 1 to 9, with no decimal
    point, before a token of the form d.ddd is the tens digit of that token. The join is a
    join of text, so the digits of the file do not change. Each other token stays as it is.
    """
    joined: list[str] = []
    index = 0
    while index < len(values):
        if (
            index + 1 < len(values)
            and tens_digit_regex.fullmatch(values[index])
            and value_below_ten_regex.fullmatch(values[index + 1])
        ):
            joined.append(values[index] + values[index + 1])
            index += 2
        else:
            joined.append(values[index])
            index += 1
    return joined


def coldata_filename(atomic_number: int, ion_stage: int) -> Path | None:
    """Path of the CMFGEN collision data file of one ion, or None if ions_data names no such file."""
    ionfiles = ions_data.get((atomic_number, ion_stage))
    if ionfiles is None or not ionfiles.coldatafilename:
        return None
    return Path(hillier_ion_folder(atomic_number, ion_stage)) / ionfiles.folder / ionfiles.coldatafilename


@contextlib.contextmanager
def open_coldata(filename: Path) -> Generator[t.IO[t.Any]]:
    """Open a collision data file. If the file is not utf-8, stop with a message that names it and the setup script."""
    try:
        with xopen_check_extension(filename) as fcoldata:
            yield fcoldata
    except UnicodeDecodeError as error:
        msg = (
            f"{filename} is not utf-8. The setup script converts the CMFGEN files to utf-8. Run"
            f" '. ./setup_cmfgen_data.sh' in {hillier_datadir}."
        )
        raise ValueError(msg) from error


def collision_file_level_names(atomic_number: int, ion_stage: int) -> set[str]:
    """Give the level names of the rows of one ion's collision data file, with no check of the values.

    The level reader keeps a level that these rows name, also if no radiative transition names
    it. The scan gives only the rows that read_coldata() takes.
    """
    filename = coldata_filename(atomic_number, ion_stage)
    # a missing file gives no names here. read_coldata() stops with the error when it reads the file.
    if filename is None or find_file_check_extension(filename) is None:
        return set()
    names: set[str] = set()
    countapplies = (atomic_number, ion_stage) not in coldata_wrong_count_ions
    inside_table = False
    number_expected_transitions = -1
    nrows = 0
    with open_coldata(filename) as fcoldata:
        for line in fcoldata:
            row = line.split()
            if not row:
                continue
            if countapplies and inside_table and 0 <= number_expected_transitions <= nrows:
                break
            if len(row) >= 2 and " ".join(row[1:]).startswith("!Number of transitions"):
                number_expected_transitions = int(row[0])
            if inside_table and re.match(r"^\*{5,}+", line.strip()):
                break
            if line.startswith(("dln_OMEGA_dlnT = T/OMEGA* dOMEGAdt for HE2", "Johnson values")):
                break
            if line.lstrip().startswith(r"Transition\T"):
                inside_table = True
                continue
            if inside_table:
                nrows += 1
                namefrom, nameto, _ = split_coldata_row(row)
                names.update((namefrom, nameto))
    return names


def read_coldata(atomic_number, ion_stage, dfenergy_levels: pl.DataFrame, args, flog):
    """Read one ion's CMFGEN effective collision strengths at the requested electron temperature.

    Returns a frame of upsilon values (see base.upsilon_schema).
    The file can give one value for a whole term where the level list is J-split. The reader
    then shares the value over the term's J levels in proportion to g_i * g_j. The sum over the
    term recovers the file's value.
    """
    logtemperatures = (atomic_number, ion_stage) in coldata_log10_temperature_ions
    splittensdigits = (atomic_number, ion_stage) in coldata_split_tens_digit_ions
    countapplies = (atomic_number, ion_stage) not in coldata_wrong_count_ions

    def temperature_k(label: str) -> float:
        # the header gives T/1e4 K, or log10(T/K) for the files of coldata_log10_temperature_ions
        return 10.0 ** fortran_float(label) if logtemperatures else fortran_float(label) * 1e4

    coldatafilename = ions_data[atomic_number, ion_stage].coldatafilename
    if (atomic_number, ion_stage) in bare_nuclei:
        return pl.DataFrame(schema=upsilon_schema)
    if not coldatafilename:
        otherion = coldata_of_other_ion.get((atomic_number, ion_stage))
        log_comment(
            flog,
            ("transitiondata",),
            "The reader reads no collision data file for this ion."
            + (
                f" The collision data file of CMFGEN for this ion holds the values of {otherion}."
                if otherion is not None
                else ""
            ),
        )
        return pl.DataFrame(schema=upsilon_schema)

    levelnames: list[str] = dfenergy_levels["levelname"].to_list()
    gvalues: list[float] = dfenergy_levels["g"].to_list()

    level_ids_of_level_name = {}
    for levelid, levelname in enumerate(levelnames):
        levelnamenoJ = levelname.split("[")[0]
        if levelname != levelnamenoJ:  # levels are J split
            level_ids_of_level_name[levelname] = [levelid]

        # keep the level ids of states that differ by J only, for the case that the level names
        # in the collision file have no J
        level_ids_of_level_name.setdefault(levelnamenoJ, []).append(levelid)

    upsilondict: dict[tuple[int, int], float] = {}
    # CMFGEN keeps one sum for each level pair in the order of the two levels in the line (LOC_INDX in
    # gen_omega_rd_v2.f). A line adds its value to the sum of its order. A pair can occur in the two orders.
    # Then OMEGA_GEN_V3 uses the sum of the order whose first line comes later.
    upsilon_of_order: dict[tuple[int, int], float] = {}
    order_of_pair: dict[tuple[int, int], tuple[int, int]] = {}
    # the levels that the oscillator file gives with no J, for a collision line that names a J of such a level
    unsplit_level_names = {levelname for levelname in levelnames if "[" not in levelname}
    # the level pairs that a line of a J of an unsplit level gives, whose lines CMFGEN adds
    summed_pairs: set[tuple[int, int]] = set()
    nlines_to_unsplit_levels = 0

    # total statistical weight per term, to share a term-resolved collision strength over its
    # J levels. It depends only on the level list, so build it once.
    g_sum_of_level_name = {
        levelname: sum(gvalues[levelid] for levelid in levelids)
        for levelname, levelids in level_ids_of_level_name.items()
    }

    filename = (
        Path(hillier_ion_folder(atomic_number, ion_stage))
        / ions_data[atomic_number, ion_stage].folder
        / coldatafilename
    )
    log_comment(
        flog, ("transitiondata",), f"The collision strengths come from {path_in_data_folder(filename, hillier_folder)}."
    )
    coll_lines_in = 0
    lines_after_count = 0
    # the lines that name a term with more than one J level, so that the reader shares their value over the levels
    termnamed_lines = 0
    number_expected_transitions = -1
    # the within-term pair loops below insert all of a name's pairs at its first mention, so
    # later mentions of the name can skip both loops
    names_expanded: set[str] = set()
    with open_coldata(filename) as fcoldata:
        header_row: list[str] = []
        temperature_index = -1
        num_expected_t_values = -1
        for line in fcoldata:
            row = line.split()
            if len(line.strip()) == 0:
                continue  # skip blank lines

            if (
                header_row != []
                and temperature_index != -1
                and num_expected_t_values != -1
                and re.match(r"^\*{5,}+", line.strip())
            ):
                log_comment(
                    flog,
                    ("transitiondata",),
                    "WARNING: The collision data file has a line of asterisks after its header. The reader takes that line as the"
                    " end of the table.",
                )
                break  # some files have lines of stars at the end, e.g. Na VI and Ne V. Stop at the first one.

            # found in ARG/III col_data
            if line.startswith(("dln_OMEGA_dlnT = T/OMEGA* dOMEGAdt for HE2", "Johnson values")):
                break

            # CMFGEN reads only the declared count of lines (DO TRANS_CNT=1,NUM_TRANS in gen_omega_rd_v2.f),
            # so a header or a keyword after them has no effect
            if countapplies and header_row != [] and 0 <= number_expected_transitions <= coll_lines_in:
                lines_after_count += 1
                continue

            if line.lstrip().startswith(r"Transition\T"):  # found the header row
                header_row = row
                if len(header_row) != num_expected_t_values + 1:
                    log_comment(
                        flog,
                        ("transitiondata",),
                        f"WARNING: The collision data file declares {num_expected_t_values:d} temperature values, but the header"
                        f" has {len(header_row):d} columns",
                    )

                    # Sc I and III have most of their temperatures commented out, so the
                    # number of expected temperatures is correct there. This test does not
                    # catch a commented header with len(header_row) == num_expected_t_values + 1.
                    # No known file has one.
                    if any(token.startswith("!") for token in header_row):
                        log_comment(
                            flog,
                            ("transitiondata",),
                            "The header comments out some temperatures. The reader assumes that the header is"
                            f" correct, num_expected_t_values={num_expected_t_values:d}",
                        )
                    else:
                        num_expected_t_values = len(header_row) - 1
                        log_comment(
                            flog,
                            ("transitiondata",),
                            "The reader assumes that the header is incorrect and sets"
                            f" num_expected_t_values={num_expected_t_values:d}",
                        )

                # a header can comment out part of its temperature list ('0.2 100.0 ! 0.5 ...').
                # The slice below counts from the end of the row, so it read the commented labels
                # as the real ones. Cut the row at the comment first. header_row keeps the full
                # row: the commented-out test above needs the '!'. Cut at the first comment token,
                # whether "!" is a token of its own or the start of a token ("!0.5").
                row = row[: next((i for i, token in enumerate(row) if token.startswith("!")), len(row))]
                temperatures = row[-num_expected_t_values:]
                best_temperature = min(temperatures, key=lambda t: abs(temperature_k(t) - args.electrontemperature))
                temperature_index = temperatures.index(best_temperature)
                if logtemperatures:
                    log_comment(
                        flog,
                        ("transitiondata",),
                        "The temperature header of the collision data file gives log10(T/K) and not T/1e4 K, so the"
                        " reader converts it. CMFGEN reads it as T/1e4 K.",
                    )
                # a file that declares 0 transitions gives a value at no temperature
                if number_expected_transitions != 0:
                    # .10g: a plain number up to ten digits, so 1.8e6 K prints as 1800000
                    temperatures_in_k = ", ".join(f"{temperature_k(t):.10g}" for t in temperatures)
                    log_comment(
                        flog,
                        ("transitiondata",),
                        f"The collision strengths are the values at {temperature_k(best_temperature):g} K."
                        f" The collision data file gives these temperatures [K]: {temperatures_in_k}.",
                    )
                continue

            if len(row) >= 2:
                row_two_to_end = " ".join(row[1:])

                if row_two_to_end.startswith("!Number of transitions"):
                    number_expected_transitions = int(row[0])
                elif row_two_to_end.startswith("!Number of T values OMEGA tabulated at"):
                    num_expected_t_values = int(row[0])
                elif (
                    # the files write "non-FILE", "non-file" and "non-FILe"
                    row_two_to_end.lower().startswith("!scaling factor for omega (non-file values)")
                    and fortran_float(row[0]) != 1.0
                ):
                    msg = f"scaling factor for OMEGA is {row[0]}, not 1. The reader does not apply a scaling factor."
                    raise ValueError(msg)

            if header_row != []:
                namefrom, nameto, upsilonvalues = split_coldata_row(row)
                if [namefrom, nameto] == row[:2]:
                    log_detail(
                        flog,
                        ("transitiondata",),
                        "collision row with no dash",
                        f"WARNING: The collision data file gives {namefrom} and {nameto} with no dash between the"
                        " two names. The reader takes the values of the row. CMFGEN finds no level pair in such a row"
                        " (gen_omega_rd_v2.f) and takes no value.",
                    )
                # a row with the count of the header keeps its tokens. Thus a plain value from 1 to 9 stays a value.
                if splittensdigits and len(upsilonvalues) > num_expected_t_values:
                    joinedvalues = join_split_tens_digits(upsilonvalues)
                    if len(joinedvalues) != len(upsilonvalues):
                        # not an assert: this validates an input file. A join that does not give the
                        # count of the header shows that the tokens are not a tens digit and its number.
                        if len(joinedvalues) != num_expected_t_values:
                            msg = (
                                f"The collision data file gives {len(upsilonvalues):d} tokens for {namefrom} ->"
                                f" {nameto}. With each tens digit joined to its number, the row has"
                                f" {len(joinedvalues):d} values, but the header declares {num_expected_t_values:d}."
                            )
                            raise ValueError(msg)
                        firstjoin = next(
                            index
                            for index, (value, token) in enumerate(zip(joinedvalues, upsilonvalues, strict=False))
                            if value != token
                        )
                        log_detail(
                            flog,
                            ("transitiondata",),
                            "collision value in two tokens",
                            f"WARNING: The collision data file gives"
                            f" {count_text(len(upsilonvalues) - len(joinedvalues), 'value')} of {namefrom} -> {nameto}"
                            " as a tens digit and the rest of the number. For example, the tokens"
                            f" '{upsilonvalues[firstjoin]}' and '{upsilonvalues[firstjoin + 1]}' give"
                            f" {joinedvalues[firstjoin]}. The reader joins the two tokens. CMFGEN reads each token as"
                            " a value.",
                        )
                        upsilonvalues = joinedvalues
                if len(upsilonvalues) < num_expected_t_values:
                    msg = (
                        f"The collision data file gives {count_text(len(upsilonvalues), 'value')} for {namefrom} ->"
                        f" {nameto}, but the header declares {num_expected_t_values:d}."
                    )
                    raise ValueError(msg)
                if len(upsilonvalues) > num_expected_t_values:
                    log_detail(
                        flog,
                        ("transitiondata",),
                        "collision row with more values",
                        f"WARNING: The collision data file gives {len(upsilonvalues):d} values for {namefrom} ->"
                        f" {nameto}, and its header declares {num_expected_t_values:d}. The reader takes the first"
                        f" {num_expected_t_values:d} values, as CMFGEN does.",
                    )
                upsilon = fortran_float(upsilonvalues[temperature_index])
                coll_lines_in += 1

                # the collision file can name a level that the oscillator file does not have.
                # A membership test, not a try/except KeyError around the whole block: that
                # would report every KeyError below as an unlisted level.
                # A line can name a J of a level that the oscillator file gives with no J: '5s_2Se[1/2]'
                # for '5s_2Se'. CMFGEN takes it as a line of that level, and adds the lines of one pair
                # (gen_omega_rd_v2.f). C IV gives such lines for each level from n = 5.
                to_unsplit_level = False
                if namefrom not in level_ids_of_level_name and namefrom.split("[")[0] in unsplit_level_names:
                    namefrom = namefrom.split("[")[0]
                    to_unsplit_level = True
                if nameto not in level_ids_of_level_name and nameto.split("[")[0] in unsplit_level_names:
                    nameto = nameto.split("[")[0]
                    to_unsplit_level = True
                if to_unsplit_level:
                    nlines_to_unsplit_levels += 1
                unlisted = [name for name in (namefrom, nameto) if name not in level_ids_of_level_name]
                if unlisted:
                    unlisted_from_message = " (unlisted)" if namefrom in unlisted else ""
                    unlisted_to_message = " (unlisted)" if nameto in unlisted else ""
                    log_detail(
                        flog,
                        ("transitiondata",),
                        "discarded upsilon",
                        f"The reader discarded upsilon={upsilon:.3f} for {namefrom}{unlisted_from_message} ->"
                        f" {nameto}{unlisted_to_message}",
                    )
                    continue
                if level_ids_of_level_name[namefrom][0] > level_ids_of_level_name[nameto][0]:
                    log_detail(
                        flog,
                        ("transitiondata",),
                        "swapped transition levels",
                        f"WARNING: The collision data file names the upper level first, so the reader swapped the two levels:"
                        f" {namefrom} {level_ids_of_level_name[namefrom]} "
                        f"-> {nameto} {level_ids_of_level_name[nameto]}.",
                    )
                    namefrom, nameto = nameto, namefrom
                    swapped = True
                else:
                    swapped = False

                if len(level_ids_of_level_name[namefrom]) > 1 or len(level_ids_of_level_name[nameto]) > 1:
                    termnamed_lines += 1

                # add forbidden collisions between states within lower and upper terms if
                # the upper and lower levels have no J specified
                for name in (namefrom, nameto):
                    if name not in names_expanded:
                        for id1 in level_ids_of_level_name[name]:
                            for id2 in level_ids_of_level_name[name]:
                                if id1 < id2 and (id1, id2) not in upsilondict:
                                    upsilondict[id1, id2] = -2.0
                        names_expanded.add(name)

                # The reader shares a term-resolved collision strength over the J levels of both
                # terms in proportion to their statistical weights:
                #     upsilon_ij = upsilon_term * (g_i / g_lower_term) * (g_j / g_upper_term)  # ruff: ignore[commented-out-code]
                # so that sum_ij upsilon_ij = upsilon_term. That makes the total term-to-term
                # rate correct (ARTIS builds the rate from upsilon_ij / g_i).
                lower_g_sum = g_sum_of_level_name[namefrom]
                upper_g_sum = g_sum_of_level_name[nameto]

                for id_lower in level_ids_of_level_name[namefrom]:
                    for id_upper in level_ids_of_level_name[nameto]:
                        if id_lower == id_upper:
                            continue
                        upsilonscaled = upsilon * (gvalues[id_lower] / lower_g_sum) * (gvalues[id_upper] / upper_g_sum)
                        # upsilon is symmetric, and the output wants lower id < upper id. The J
                        # levels of the two terms can interleave, so order the key and do not
                        # drop the pairs that come out reversed.
                        key = (min(id_lower, id_upper), max(id_lower, id_upper))
                        order = (id_upper, id_lower) if swapped else (id_lower, id_upper)
                        # the summary line after the loop reports the lines that name a J of an unsplit level
                        if to_unsplit_level:
                            summed_pairs.add(key)
                        if order in upsilon_of_order:
                            if key not in summed_pairs:
                                result = (
                                    f" to the collision strength {upsilon_of_order[order]:.2e}, as CMFGEN does."
                                    if order_of_pair[key] == order
                                    else f" to the sum {upsilon_of_order[order]:.2e} of this order of the levels. The"
                                    " collision strength comes from the other order, as CMFGEN does."
                                )
                                log_detail(
                                    flog,
                                    ("transitiondata",),
                                    "repeated collisional transition",
                                    f"WARNING: The collision data file has a second line for the transition {namefrom}"
                                    f" <-> {nameto} ({key[0]} -> {key[1]}). The reader adds the new value"
                                    f" {upsilonscaled:.2e}{result}",
                                )
                            upsilon_of_order[order] += upsilonscaled
                        else:
                            if key in order_of_pair and key not in summed_pairs:
                                log_detail(
                                    flog,
                                    ("transitiondata",),
                                    "collisional transition in the two orders",
                                    f"WARNING: The collision data file gives the transition {namefrom} <-> {nameto}"
                                    f" ({key[0]} -> {key[1]}) in the two orders of its levels. The reader takes the"
                                    f" new value {upsilonscaled:.2e} in place of the collision strength"
                                    f" {upsilondict[key]:.2e}, as CMFGEN does.",
                                )
                            upsilon_of_order[order] = upsilonscaled
                            order_of_pair[key] = order
                        upsilondict[key] = upsilon_of_order[order_of_pair[key]]

    if nlines_to_unsplit_levels > 0:
        log_comment(
            flog,
            ("transitiondata",),
            f"{nlines_to_unsplit_levels:d} lines of the collision data file name a J of a level that the oscillator file"
            " gives with no J. The reader takes such a line as a line of that level, and adds the lines of one pair,"
            " as CMFGEN does.",
        )

    if number_expected_transitions == 0 and lines_after_count > 0:
        # CMFGEN takes no value from such a file (gen_omega_rd_v2.f). Co I gives six lines of 1.0
        # and the text "Set to zero for the time being".
        log_comment(
            flog,
            ("transitiondata",),
            "WARNING: The collision data file declares 0 transitions but has"
            f" {count_text(lines_after_count, 'line')}. The reader takes no collision strength from it, as CMFGEN does.",
        )
        return pl.DataFrame(schema=upsilon_schema)

    if termnamed_lines > 0:
        log_comment(
            flog,
            ("transitiondata",),
            f"In {count_text(termnamed_lines, 'line')} of the collision data file, a name with no J value gives a term"
            " with more than one J level. The reader shares such a collision strength over the J levels in proportion"
            " to their statistical weights.",
        )

    if number_expected_transitions < 0:
        log_comment(flog, ("transitiondata",), "WARNING: The collision data file has no '!Number of transitions' line.")
    elif number_expected_transitions == 0:
        log_comment(
            flog,
            ("transitiondata",),
            "The collision data file declares 0 transitions and gives no collision strength.",
        )
    elif coll_lines_in < number_expected_transitions:
        msg = f"the file declares {number_expected_transitions:d} transitions but has only {coll_lines_in:d}"
        raise ValueError(msg)
    elif lines_after_count > 0:
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: The collision data file declares {count_text(number_expected_transitions, 'transition')} but has"
            f" {coll_lines_in + lines_after_count:d} lines. The reader takes only the first"
            f" {count_text(number_expected_transitions, 'line')}, as CMFGEN does.",
        )
    elif coll_lines_in > number_expected_transitions:
        log_comment(
            flog,
            ("transitiondata",),
            f"WARNING: The collision data file declares {count_text(number_expected_transitions, 'transition')} but has"
            f" {coll_lines_in:d} lines. The reader takes all {coll_lines_in:d} lines, because the declared count is out"
            f" of date. CMFGEN takes only the first {count_text(number_expected_transitions, 'line')}.",
        )

    return upsilon_frame(upsilondict)


def strip_name_separators(levelname: str) -> str:
    """Remove the characters that a phot file and an oscillator file put between the parts of a name.

    A phot file does not always separate the parts of a target name the way the oscillator file of
    the upper ion does. F II names a target '2s2_2p3(2Do)' where F III has '2s2_2p3_2Do', and O IV
    names '2s2p3Po' where O V has '2s_2p_3Po'. The underscore and the parentheses carry no other
    meaning in these names. A comparison with them removed still matches the shells and the term
    exactly. Over the whole CMFGEN corpus, no two level names of one ion become the same string.
    get_photoiontargetfractions() rejects a name part that matches more than one level name.
    """
    return levelname.replace("_", "").replace("(", "").replace(")", "")


def get_photoiontargetfractions(
    dfenergy_levels,
    dfenergy_levels_upperion,
    photoion_targetconfigs: list[list[tuple[str, float]] | None] | None,
    flog,
) -> list[list[tuple[int, float]]]:
    """Resolve each level's photoionisation targets from configuration names to upper-ion ids.

    Returns, per zero-based level id, a list of (upper ion level id, fraction) pairs. Each upper
    ion level occurs one time only: two target configurations that come to the same level get one
    entry with the summed fraction. A target configuration that names several J-split levels of
    the upper ion shares its fraction over them in proportion to their statistical weights. For a
    name that matches no level, the comparison runs again with the separators removed. If that
    also fails, the target becomes the upper ion's ground state. A level with no cross section
    data (None) keeps an empty target list, and write_phixs_data() skips it.

    In the second comparison, each part of the name must come to one level name of the upper ion.
    A part that matches more than one name is ambiguous, and this function raises a ValueError.
    """
    targetlist: list[list[tuple[int, float]]] = [[] for _ in range(dfenergy_levels.height)]
    targetlist_of_targetconfig: dict[str, list[tuple[int, float]]] = {}

    if photoion_targetconfigs is None:
        return targetlist

    # The comparison is per target configuration, not per level. Pull the names out one time.
    uppernamenoj_of_levelid = [levelname.split("[")[0] for levelname in dfenergy_levels_upperion["levelname"].to_list()]
    strippednames_of_levelid = [strip_name_separators(levelname) for levelname in uppernamenoj_of_levelid]

    for lowerlevelid in range(dfenergy_levels.height):
        targetconfig_fractions = photoion_targetconfigs[lowerlevelid]
        if targetconfig_fractions is None:
            continue  # photoionisation flagged as not available

        # The dict key is the upper ion level id. Two target configurations of one level can come
        # to the same upper ion level. ARTIS gives each entry of the list its own target.
        fraction_of_upperlevelid: defaultdict[int, float] = defaultdict(float)

        for targetconfig, targetconfig_fraction in targetconfig_fractions:
            if targetconfig not in targetlist_of_targetconfig:
                # sometimes the target has a slash, e.g. '3d7_4Fe/3d7_a4Fe'.
                # Split on the slash and match all parts.
                targetconfiglist = targetconfig.split("/")
                upperionlevelids = [
                    upperlevelid
                    for upperlevelid, upperlevelnamenoj in enumerate(uppernamenoj_of_levelid)
                    if upperlevelnamenoj in targetconfiglist
                ]
                if not upperionlevelids:
                    # The two files do not always separate the parts of a name the same way.
                    # Compare again with the separators removed before the ground state fallback.
                    targetconfiglist_stripped = [strip_name_separators(part) for part in targetconfiglist]
                    upperionlevelids = [
                        upperlevelid
                        for upperlevelid, strippedname in enumerate(strippednames_of_levelid)
                        if strippedname in targetconfiglist_stripped
                    ]
                    if upperionlevelids:
                        # The share by statistical weight is correct over the J levels of one
                        # name, and over the names of a slash list. A part that matches two names
                        # would split its fraction between two different levels. No ion of the
                        # corpus has such a part, and this check keeps that true. Not an assert:
                        # it guards written output and must survive -O.
                        names_of_strippedname: defaultdict[str, set[str]] = defaultdict(set)
                        for levelid in upperionlevelids:
                            names_of_strippedname[strippednames_of_levelid[levelid]].add(
                                uppernamenoj_of_levelid[levelid]
                            )
                        for strippedpart, partnames in names_of_strippedname.items():
                            if len(partnames) > 1:
                                msg = (
                                    f"Photoionisation target part '{strippedpart}' of '{targetconfig}' matched"
                                    f" more than one level name of the upper ion: {sorted(partnames)}."
                                    " The match ignores the name separators. The part is ambiguous, so"
                                    " artisatomic cannot share the fraction."
                                )
                                log_and_print(flog, f"ERROR: {msg}")
                                raise ValueError(msg)
                        matchednames = sorted(
                            {name for partnames in names_of_strippedname.values() for name in partnames}
                        )
                        # one time for each target name, so the comment block gets the line also
                        separatorsmessage = (
                            f"Photoionisation target '{targetconfig}' matched {matchednames} of the upper ion"
                            " with the name separators removed"
                        )
                        log_comment(flog, ("phixsdata",), separatorsmessage)
                if not upperionlevelids:
                    # This choice sets the upper_level of each table of this target. The loop comes
                    # here one time for each target name, so the comment block gets the line also.
                    fallbackwarning = (
                        f"WARNING: photoionisation target '{targetconfig}' matched no level of the upper ion,"
                        " so the ground level of the upper ion is the target."
                    )
                    log_comment(flog, ("phixsdata",), fallbackwarning)
                    upperionlevelids = [0]  # the upper ion's ground state

                summed_statistical_weights = sum(
                    float(dfenergy_levels_upperion["g"][levelid]) for levelid in upperionlevelids
                )
                targetlist_of_targetconfig[targetconfig] = [
                    (upperionlevelid, dfenergy_levels_upperion["g"][upperionlevelid] / summed_statistical_weights)
                    for upperionlevelid in upperionlevelids
                ]

            for upperlevelid, statweight_fraction in targetlist_of_targetconfig[targetconfig]:
                fraction_of_upperlevelid[upperlevelid] += targetconfig_fraction * statweight_fraction

        # the upper ion's ground state where no target matched at all
        targetlist[lowerlevelid] = list(fraction_of_upperlevelid.items()) or [(0, 1.0)]

    return targetlist


def read_hyd_table_file(
    filename: str, start_marker: str, del_marker: str
) -> tuple[int, float, float, list[tuple[tuple[int, ...], list[float]]]]:
    """Read a CMFGEN hydrogenic table file: the largest n, the start and step of log10(u), and the tables.

    Each table has the integer key of its header line (n, or n and l) and its values. A marker is the
    second token of its line, because the Gaunt file has more text after its marker.
    """
    max_n = -1
    start_u = 0.0
    del_u = 0.0
    tables: list[tuple[tuple[int, ...], list[float]]] = []
    with xopen_check_extension(filename) as fhyd:
        for line in fhyd:
            row = line.split()
            if " ".join(row[1:]) == "!Maximum principal quantum number":
                max_n = int(row[0])

            if len(row) > 1:
                if row[1] == start_marker:
                    start_u = fortran_float(row[0])
                elif row[1] == del_marker:
                    del_u = fortran_float(row[0])

            if max_n >= 0 and not line.strip():
                break

        for line in fhyd:
            if not line.strip():
                continue

            *key, num_points = (int(x) for x in line.split())

            values: list[float] = []
            for valueline in fhyd:
                values += [float(x) for x in valueline.split()]
                if len(values) == num_points:
                    break
                if len(values) > num_points:
                    msg = f"too many data points for {key}: the table declares {num_points} but has {len(values)}"
                    raise ValueError(msg)

            if len(values) != num_points:
                msg = (
                    f"{filename} ends inside the table {key}: the table declares {num_points} values, not {len(values)}"
                )
                raise ValueError(msg)

            tables.append((tuple(key), values))

    return max_n, start_u, del_u, tables


def read_hyd_phixsdata() -> None:
    """Load the hydrogenic photoionisation tables that the type 2, 3 and 8 fits interpolate.

    Fills the module-level hyd_phixs / hyd_gaunt tables. get_hydrogenic_n_phixstable() and
    read_phixs_tables() call this first. A caller of get_hydrogenic_nl_phixstable() must call it
    itself. A second call does nothing. The thresholds come from the H I level list, so the index
    of that list must be the principal quantum number.
    """
    global max_hyd_l_n, max_hyd_gaunt_n
    if max_hyd_l_n != -1 and max_hyd_gaunt_n != -1:
        return

    # the hydrogenic estimate of an ion of a different handler reads these tables also
    check_data_folder()

    with Path(os.devnull).open("w", encoding="utf-8") as devnull:
        _hillier_ionization_energy_ev, dfhillier_energy_levels, _transitions = read_levels_and_transitions(
            1, 1, devnull
        )

    # the index of the tables below is the principal quantum number, so the H I level list must
    # have every level. The check exists because read_levels_and_transitions() drops levels with
    # no transitions. Not an assert: every hydrogenic threshold depends on it, so it must survive
    # python -O.
    if dfhillier_energy_levels["hillierlevelid"].to_list() != list(range(1, dfhillier_energy_levels.height + 1)):
        msg = (
            "The index of the H I level list is not the principal quantum number. The hydrogenic"
            " cross section thresholds would then come from the wrong levels."
        )
        raise ValueError(msg)
    # the index is n - 1, i.e. the ionisation threshold wavelength of the level with principal
    # quantum number n
    lambdaangstrom_of_n = dfhillier_energy_levels["lambdaangstrom"].to_list()

    hyd_filename = hillier_ion_folder(1, 1) + "/5dec96/hyd_l_data.dat"
    print(f"Reading hydrogen photoionisation cross sections from {hyd_filename}")
    max_hyd_l_n, l_start_u, l_del_u, l_tables = read_hyd_table_file(hyd_filename, "!L_ST_U", "!L_DEL_U")
    for (n, l), xs_values in l_tables:
        e_threshold_ev = hc_in_ev_angstrom / lambdaangstrom_of_n[n - 1]
        hyd_phixs_energygrid_ryd[n, l] = np.array(
            [e_threshold_ev / ryd_to_ev * 10 ** (l_start_u + l_del_u * index) for index in range(len(xs_values))]
        )
        # cross sections in Megabarns: the table holds log10(sigma) in CMFGEN's internal
        # unit of 1e-10 cm^2, and 1 Mb = 1e-18 cm^2
        hyd_phixs[n, l] = np.array([10 ** (8 + logxs) for logxs in xs_values])

    hyd_filename = hyd_gaunt_filename()
    print(f"Reading hydrogen Gaunt factors from {hyd_filename}")
    max_hyd_gaunt_n, n_start_u, n_del_u, gaunt_tables = read_hyd_table_file(hyd_filename, "!N_ST_U", "!N_DEL_U")
    for (n,), gaunt_values in gaunt_tables:
        e_threshold_ev = hc_in_ev_angstrom / lambdaangstrom_of_n[n - 1]
        hyd_gaunt_energygrid_ryd[n] = [
            e_threshold_ev / ryd_to_ev * 10 ** (n_start_u + n_del_u * index) for index in range(len(gaunt_values))
        ]
        hyd_gaunt_factor[n] = gaunt_values


def extend_ion_list(
    ion_handlers: list[tuple[int, list[tuple[int, str]]]],
):
    """Add every ion with CMFGEN data to ion_handlers under the "cmfgen" handler."""
    cmfgenions = list(ions_data)

    return add_handlers_if_not_set(
        ion_handlers,
        cmfgenions,
        "cmfgen",
    )
