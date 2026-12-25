"""Read levels and transitions from FAC and cFAC output, an early version of the Floers+25 data.

The Floers+25 paper is Flörs, A., da Silva, R. F., Marques, J. P., Sampaio, J. M., Martínez-Pinedo, G.
(2026), Phys. Rev. D, 113, 063041, doi:10.1103/jxqw-7ynk. FAC is the Flexible Atomic Code of Gu, M. F.
(2008), Can. J. Phys., 86, 675-689, doi:10.1139/p07-197. cFAC is its fork at
https://github.com/fnevgeny/cfac.
"""

import os
import re
import string
from pathlib import Path

import polars as pl

from artisatomic.base import add_handlers_if_not_set
from artisatomic.base import check_no_nulls
from artisatomic.base import check_row_count
from artisatomic.base import compression_extensions
from artisatomic.base import drop_transitions_of_levels
from artisatomic.base import elsymbols
from artisatomic.base import EnergyLevel
from artisatomic.base import fixed_width_column
from artisatomic.base import hc_in_ev_cm
from artisatomic.base import levelid_of_fileindex_map
from artisatomic.base import log_comment
from artisatomic.base import nist_ionization_energy_ev
from artisatomic.base import null_if_blank
from artisatomic.base import path_for_log
from artisatomic.base import resolve_transition_levelid_columns
from artisatomic.base import roman_numerals
from artisatomic.base import scan_file_lines
from artisatomic.base import split_element_ionstage_str
from artisatomic.base import split_levels_above_ionization
from artisatomic.base import xopen_check_extension
from artisatomic.levelnames import parse_orbital_n
from artisatomic.readfloers25data import reference as floers25_reference

fac_reference = "FAC: Gu, M. F. (2008), Can. J. Phys., 86, 675-689, doi:10.1139/p07-197"
source = "FAC and cFAC output, an early version of the calibrated Floers+25 data"
source_uranium = "FAC output of the convergence study of Nd and U (folder Paper_Nd_U) that came with the Floers+25 data"
description = f"{source}. {floers25_reference}. {fac_reference}"
description_uranium = f"{source_uranium}. {floers25_reference}. {fac_reference}"
# the two sources have the same references, so the list of the handlers gives them one time
source_summary = f"{source}. U II and U III: {source_uranium}. {floers25_reference}. {fac_reference}"


def description_of_ion(atomic_number: int, ion_stage: int) -> str:
    """Give the "source:" line of an ion. U II and U III come from a separate convergence study."""
    return description_uranium if atomic_number == 92 and ion_stage in {2, 3} else description


def get_basepath() -> Path:
    """Return the directory that holds the OptimizedFAC lanthanide data.

    ARTISATOMIC_FAC_PATH overrides the directory that this function searches. The default is the
    mount path of the shared Google Drive.
    """
    default = Path.home() / "Google Drive/Shared drives/Atomic Data Group/OptimizedFACdata"
    return Path(os.environ.get("ARTISATOMIC_FAC_PATH", default)) / "OptimizedFAC_lanthanides_calibrated"


def parse_fixed_width(
    filename: Path | str, skip_lines: int, columns: list[tuple[str, int, int, type[pl.DataType]]]
) -> pl.DataFrame:
    """Cut fixed-width columns out of an FAC or cFAC ascii table.

    Each entry of columns names the column, its first character, its last character (exclusive),
    and its type. The table starts after skip_lines lines that hold text.

    The count of skip_lines does not include a blank line. FAC writes one in the header of every
    file, and another after the last row of a table.
    """
    return (
        scan_file_lines(filename)
        # a blank line gives null here, and the filter drops it
        .filter(pl.col("line").str.contains(r"\S"))
        .slice(skip_lines)
        .select(
            null_if_blank(fixed_width_column(start, end - start)).cast(dtype).alias(name)
            for name, start, end, dtype in columns
        )
        .collect()
    )


def read_header(filename: Path | str) -> tuple[str, list[str]]:
    """Return the name of the code that wrote the file, "FAC" or "cFAC", and the header lines."""
    with xopen_check_extension(filename, mode="rt", encoding="utf-8") as f:
        headerlines = [f.readline() for _ in range(11)]
    code = headerlines[0].split(" ")[0]
    if code not in {"FAC", "cFAC"}:
        msg = f"The first line of {filename} names neither FAC nor cFAC"
        raise ValueError(msg)
    return code, headerlines


def GetLevels(filename: Path | str) -> pl.DataFrame:
    """Get a dataframe of every energy level in the ascii level output of FAC or cFAC."""
    code, headerlines = read_header(filename)
    print("FAC/cFAC: ", code)
    config_start, config_end = (76, 125) if code == "FAC" else (43, 150)
    levels = parse_fixed_width(
        filename,
        skip_lines=11,
        columns=[
            ("Ilev", 0, 7, pl.Int64),
            ("Energy_ev", 14, 30, pl.Float64),
            ("P", 30, 31, pl.Int64),
            ("2J", 38, 43, pl.Int64),
            ("Config", config_start, config_end, pl.String),
        ],
    )
    check_no_nulls(levels, "The FAC levels file")

    # FAC separates the parts of a configuration with a full stop. cFAC puts a second field after
    # the configuration, with two or more spaces between.
    config = pl.col("Config")
    config = config.str.replace_all(".", " ", literal=True) if code == "FAC" else config.str.replace(r"\s{2,}.*$", "")

    # remove only a lone occupation of 1 ("6s1" -> "6s"); occupations of 10-14 keep their digits.
    # The regex engine of polars supports no lookaround, so this runs in Python.
    lone_occupation_1 = re.compile(r"(?<=[spdfg])1(?![0-9])")
    levels = levels.select(
        pl.col("Ilev"),
        config.map_elements(lambda s: lone_occupation_1.sub("", s), return_dtype=pl.String),
        pl.col("P"),
        (pl.col("2J") + 1).alias("g"),
        pl.col("Energy_ev"),
        # numpy divides, not polars: polars multiplies by the reciprocal, which differs by one
        # unit in the last place. write_adata() prints 16 decimals, so that difference shows
        energypercm=pl.Series(levels["Energy_ev"].to_numpy() / hc_in_ev_cm),
    )

    levels = check_row_count(levels, headerlines, "NLEV", "=", "The FAC levels file")

    # Two levels can share the lowest energy (Dy III: Ilev 0 and Ilev 62 at 0.0). The header line
    # "E0 = 62, ..." names the ground level, so that level comes first. The stable sort by energy
    # in read_levels_data() then makes it level id 0.
    groundmatch = re.match(r"\s*E0\s*=\s*(\d+)", headerlines[7])
    if groundmatch is not None:
        groundilev = int(groundmatch[1])
        isground = pl.col("Ilev") == groundilev
        levels = pl.concat([levels.filter(isground), levels.filter(~isground)])
    return levels


def GetLines(filename: Path | str) -> pl.DataFrame:
    """Get a frame of the transitions in the ascii transition output of FAC or cFAC.

    FAC writes one row with "%6d %2d %6d %2d %13.6E %13.6E %13.6E %13.6E". The fields are the
    upper level, its 2J, the lower level, its 2J, the transition energy, gf, A, and the monopole.
    """
    code, headerlines = read_header(filename)
    avalue_start, avalue_end = (48, 61) if code == "FAC" else (61, 75)
    lines = parse_fixed_width(
        filename,
        skip_lines=12,
        columns=[("Upper", 0, 6, pl.Int64), ("Lower", 10, 16, pl.Int64), ("A", avalue_start, avalue_end, pl.Float64)],
    )
    sourcename = f"The {code} transitions file"
    return check_row_count(check_no_nulls(lines, sourcename), headerlines, "NTRANS", "=", sourcename)


def extend_ion_list(ion_handlers):
    """Add every ion with an FAC data file to ion_handlers under the "fac" handler."""
    basepath = get_basepath()
    if not basepath.is_dir():
        msg = (
            f"FAC data directory {basepath} not found."
            " Set ARTISATOMIC_FAC_PATH to the directory that holds the OptimizedFAC_lanthanides* folders."
        )
        raise FileNotFoundError(msg)

    facions = set()
    for extension in compression_extensions:
        for path in basepath.glob(f"**/*.lev.asc{extension}"):
            ionstr = (
                path.name.removesuffix(extension).removesuffix(".lev.asc").lstrip(string.digits).removesuffix("_calib")
            )
            try:
                facions.add(split_element_ionstage_str(ionstr))
            except ValueError:
                # for example a copy of a file that a sync program makes, "58CeIII_calib (1).lev.asc"
                print(f"WARNING: the FAC discovery skips {path}, because its name gives no ion")

    return add_handlers_if_not_set(ion_handlers, sorted(facions), "fac")


def read_levels_data(dflevels):
    """Convert the FAC level table to level tuples, in the energy order of the sorted frame.

    Also returns the map from the file's Ilev to the zero-based level id, which read_lines_data()
    needs because the sort by energy reorders the levels.
    """
    # the sort is stable, so levels of one energy keep the order of the file
    dflevels = dflevels.sort("energypercm", maintain_order=True)

    energy_levels = [
        # Config is not unique (levels of one configuration differ in J), so append the FAC level
        # index. The configuration stays first, for get_level_valence_n() and the adata.txt comment.
        EnergyLevel(
            levelname=f"{row['Config']} Ilev={int(row['Ilev'])}",
            parity=row["P"],
            g=row["g"],
            energyabovegsinpercm=float(row["energypercm"]),
        )
        for row in dflevels.iter_rows(named=True)
    ]

    return energy_levels, levelid_of_fileindex_map(dflevels["Ilev"], "the FAC levels file")


def read_lines_data(dflines, ilev_enlevelindex_map) -> pl.DataFrame:
    """Convert FAC lines to transitions referencing zero-based level ids.

    A line that names an Ilev that the level file does not have stops the run. The lower id comes first.
    """
    return resolve_transition_levelid_columns(
        dflines, "Lower", "Upper", ilev_enlevelindex_map, "the FAC transitions file"
    ).with_columns(dflines["A"])


def read_levels_and_transitions(atomic_number, ion_stage, flog):
    """Read one ion from the FAC data set, an early version of the Floers+25 calibrated data."""
    elsym = elsymbols[atomic_number]
    ion_stage_roman = roman_numerals[ion_stage]

    # The comment lines give the folder of the ion relative to this folder. A user sets the path
    # of the data with ARTISATOMIC_FAC_PATH, so no part of that path must go into an output file.
    logged_root = get_basepath()
    ionstr = f"{atomic_number}{elsym}{ion_stage_roman}_calib"
    ion_folder = logged_root / ionstr

    if atomic_number == 92 and ion_stage in {2, 3}:
        # U II and U III come from a separate convergence study. Its folder Paper_Nd_U sits beside
        # the OptimizedFACdata directory, two levels above the OptimizedFAC_lanthanides folder.
        logged_root = logged_root.parent.parent
        ionstr = f"{elsym}{ion_stage_roman}_convergence_t22_n30_calibrated"
        ion_folder = logged_root / "Paper_Nd_U" / "FAC" / ionstr

    levels_file = ion_folder / f"{ionstr}.lev.asc"
    lines_file = ion_folder / f"{ionstr}.tr.asc"

    log_comment(flog, ("adata",), f"The levels come from {path_for_log(levels_file, relative_to=logged_root)}.")
    log_comment(
        flog, ("transitiondata",), f"The transitions come from {path_for_log(lines_file, relative_to=logged_root)}."
    )

    ionization_energy_in_ev = nist_ionization_energy_ev(atomic_number, ion_stage, flog)

    dfalllevels = GetLevels(filename=levels_file)
    dflevels, ilevs_above_ionization = split_levels_above_ionization(
        dfalllevels, "energypercm", "Ilev", ionization_energy_in_ev, atomic_number, ion_stage, flog
    )

    energy_levels, ilev_enlevelindex_map = read_levels_data(dflevels)

    dfalllines = GetLines(filename=lines_file)

    dflines = drop_transitions_of_levels(
        dfalllines, "Lower", "Upper", ilevs_above_ionization, "The FAC transitions file", flog
    )

    transitions = read_lines_data(dflines, ilev_enlevelindex_map)

    return ionization_energy_in_ev, energy_levels, transitions


def get_level_valence_n(levelname: str) -> int | None:
    """Principal quantum number of the valence electron in an FAC level name, or None if the name gives no n."""
    # level names are "<configuration> Ilev=<index>", and the configuration itself contains
    # spaces. Drop the index suffix first, then take the last orbital
    part = levelname.split(" Ilev=", maxsplit=1)[0].rsplit(" ", maxsplit=1)[-1]
    return parse_orbital_n(part)
