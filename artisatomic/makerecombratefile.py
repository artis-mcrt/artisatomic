#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Write recombrates.txt from the Nahar total recombination rate files.

The program reads compositiondata.txt in the output folder. Run makeartisatomicfiles before this program.
"""

import argparse
import importlib
import os
import re
import typing as t
from pathlib import Path

import argcomplete
import numpy as np
from artistools.atomic import get_composition_data

from artisatomic.base import elsymbols
from artisatomic.base import open_for_atomic_write
from artisatomic.base import PYDIR
from artisatomic.base import to_ascii


class RecombRow(t.NamedTuple):
    """One row of a Nahar .rrc total recombination rate table."""

    logT: float  # ruff: ignore[mixed-case-variable-in-class-scope]  # the name matches the Nahar header
    RRC_low_n: float
    RRC_total: float


def read_nahar_rrcfile(filename) -> list[RecombRow]:
    """Read a Nahar total recombination rate file (.rrc) as a table of temperature and rate."""
    header_row: list[str] = []
    with Path(filename).open(encoding="utf-8") as filein:
        while True:
            line = filein.readline()
            if not line:  # end of file, otherwise a file without the marker would loop forever
                break
            if line.strip().startswith("TOTAL RECOMBINATION RATE"):
                filein.readline()
                filein.readline()
                header_row = filein.readline().strip().replace(" n)", "-n)").split()
                break

        if not header_row:
            msg = "the file has no header row"
            raise ValueError(msg)

        index_logt = header_row.index("log(T)")
        index_low_n = header_row.index("RRC(low-n)")
        index_tot = header_row.index("RRC(total)")

        records = []
        for line in filein:
            if row := line.split():
                if len(row) != len(header_row):
                    msg = f"The row does not have the number of items of the header:\n{header_row}\n{row}"
                    raise ValueError(msg)
                records.append(RecombRow(*[float(row[index]) for index in [index_logt, index_low_n, index_tot]]))

    # ARTIS stops for an ion with no temperature in its block, so a file with no rows must stop here
    if not records:
        msg = f"{filename} has a header row and no data rows"
        raise ValueError(msg)

    return records


def nahar_file_prefix(atomic_number: int, lowerionstage: int) -> str:
    """Give the start of the name of a Nahar file. The name has the ion stage of the ion after the recombination."""
    return f"{elsymbols[atomic_number].lower()}{lowerionstage}"


def find_nahar_file(naharpath: Path, atomic_number: int, lowerionstage: int) -> Path | None:
    """Give the Nahar file of the recombination to the ion stage lowerionstage, or None if there is none.

    The glob also finds a copy that a sync client made, for example "fe2.rrc (1).txt". Such a copy
    can have an earlier version of the data, so the function skips a name with a space or a
    bracket, with a warning. If more than one file remains, the function takes the first name in
    sorted order, with a warning.
    """
    prefix = nahar_file_prefix(atomic_number, lowerionstage)
    name_regex = re.compile(rf"{re.escape(prefix)}\.rrc[A-Za-z0-9._-]*\.txt")
    rrcfiles = []
    for rrcfile in sorted(naharpath.glob(f"{prefix}.rrc*.txt")):
        if name_regex.fullmatch(rrcfile.name) is None:
            print(f"WARNING: The program skipped the file {rrcfile.name}, because the name is not {prefix}.rrc*.txt")
            continue
        rrcfiles.append(rrcfile)
    if len(rrcfiles) > 1:
        print(
            f"WARNING: {len(rrcfiles)} files have the name {prefix}.rrc*.txt. The program uses {rrcfiles[0].name}"
            f" and not {', '.join(rrcfile.name for rrcfile in rrcfiles[1:])}."
        )
    return rrcfiles[0] if rrcfiles else None


class TotalRateTable(t.NamedTuple):
    """The table of a CHIANTI file of total recombination rates (.trparams)."""

    temperatures: np.ndarray  # K
    rates: np.ndarray  # cm^3/s
    # the comment lines of the file, which give the reference of the rates
    comment: list[str]


def find_chianti_trparams_file(atomic_number: int, upperionstage: int) -> Path | None:
    """Give the CHIANTI file of total recombination rates of the ion stage upperionstage, or None if there is none.

    The name of the file is the ion before the recombination, as for each other file of CHIANTI.
    For example, fe_3.trparams holds the rates of the recombination from Fe III to Fe II.

    The environment variable XUVTOP gives the folder of the CHIANTI database, as it does for
    ChiantiPy. With no such variable, the function finds no file.

    If the name is a link with no target or a folder, read_chianti_trparams() stops the run.
    """
    xuvtop = os.environ.get("XUVTOP", "")
    if not xuvtop:
        return None
    elsymbol = elsymbols[atomic_number].lower()
    ionname = f"{elsymbol}_{upperionstage}"
    trparamsfile = Path(xuvtop) / elsymbol / ionname / f"{ionname}.trparams"
    return trparamsfile if trparamsfile.exists(follow_symlinks=False) else None


def read_chianti_trparams(filename: Path) -> TotalRateTable:
    """Read a CHIANTI file of total recombination rates (.trparams).

    The first line gives the count of the rows. Each row gives a temperature in K and a rate
    coefficient in cm^3/s. A line with -1 ends the rows. The comment lines follow, to the next
    line with -1.

    The function stops for a file with a different structure. The caller must not replace such a
    file with the sum of the radiative and the dielectronic rate. The sum is a different data set.
    """
    with filename.open(encoding="utf-8", errors="replace") as filein:
        lines = [line.strip() for line in filein]

    try:
        rowcount = int(lines[0])
        rows = [[float(item) for item in line.split()] for line in lines[1 : 1 + rowcount]]
    except (IndexError, ValueError) as err:
        msg = f"{filename} does not start with a count line and that count of rows of numbers"
        raise ValueError(msg) from err
    # a file with fewer rows than the count has no line at the place of the line with -1
    if rowcount < 1 or any(len(row) != 2 for row in rows) or lines[1 + rowcount : 2 + rowcount] != ["-1"]:
        msg = f"{filename} does not have {rowcount} rows of a temperature and a rate before a line with -1"
        raise ValueError(msg)

    temperatures = np.array([row[0] for row in rows])
    rates = np.array([row[1] for row in rows])
    # the interpolation uses the logarithms, and it needs the temperatures in ascending order
    if not (
        np.all(np.isfinite(temperatures))
        and np.all(np.isfinite(rates))
        and temperatures[0] > 0.0
        and np.all(np.diff(temperatures) > 0.0)
        and np.all(rates > 0.0)
    ):
        msg = f"{filename} has a value that is not a positive finite number, or temperatures that do not increase"
        raise ValueError(msg)

    comment = []
    for line in lines[2 + rowcount :]:
        if line == "-1":
            break
        if text := line.lstrip("%").strip():
            comment.append(text)
    return TotalRateTable(temperatures, rates, comment)


# A .trparams file gives a grid point with four digits, for example 1.9950e+01 for 10^1.3. The first
# temperature can thus be above its grid point, and the last temperature below its grid point, by 6e-5
# in log10(T) at most.
trparams_logtemperature_tolerance = 1e-3


def interpolate_total_rates(table: TotalRateTable, arr_logT: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give the grid points of log10(T) that the table covers, and the total rate at each of them.

    The interpolation is linear in log(T) and log(rate). Some tables stop their grid of 0.1 dex at
    1e7 K and add one point at 1e9 K, with a rate proportional to T^-1.5. The linear interpolation
    keeps that power law between the two points. The CHIANTI routine ch_tot_recomb.pro uses a
    cubic spline in the same two logarithms, which gives a different result only between two
    points of a table.

    The function does not extrapolate. A grid point that is more than trparams_logtemperature_tolerance
    outside the table gets no rate. A nearer grid point gets the end value of the table.
    """
    table_logT = np.log10(table.temperatures)
    covered = (arr_logT >= table_logT[0] - trparams_logtemperature_tolerance) & (
        arr_logT <= table_logT[-1] + trparams_logtemperature_tolerance
    )
    covered_logT = arr_logT[covered]
    # np.interp() gives the end value for a grid point that is outside the table by less than the tolerance
    return covered_logT, 10 ** np.interp(covered_logT, table_logT, np.log10(table.rates))


def import_chianti_core(firstion: str) -> t.Any:
    """Import ChiantiPy.core, and name the missing module if the import fails.

    The import is not at the top of the file. ChiantiPy takes 0.6 s to import and writes four
    warning lines. A run with a Nahar file for every ion never calls this function.

    ChiantiPy is in the optional chianti extra, so a checkout without that extra has no module
    to resolve. import_module() keeps the checkers away from the name. A plain import statement
    needs a suppression comment, and pyrefly then reports that comment as unused when the extra
    is present.

    ChiantiPy imports matplotlib and scipy at module level, so err.name names the module that is
    absent. firstion names the first ion that has no Nahar file and no .trparams file.

    ChiantiPy imports without XUVTOP, and ch.ion() then fails with a KeyError. The function therefore
    raises ValueError if XUVTOP is not set.
    """
    reason = (
        f"The program found no Nahar file and no CHIANTI .trparams file for {firstion}, so the rates come from"
        " ChiantiPy."
    )
    xuvtop_advice = (
        ""
        if os.environ.get("XUVTOP", "")
        else " The environment variable XUVTOP is not set. Set it to the folder of the CHIANTI database."
    )
    try:
        chianti_core = importlib.import_module("ChiantiPy.core")
    except ModuleNotFoundError as err:
        msg = (
            f"{reason} The module {err.name} is not installed.{xuvtop_advice} Install the chianti extra:"
            " uv sync --frozen --extra chianti"
        )
        raise ModuleNotFoundError(msg) from err
    if xuvtop_advice:
        raise ValueError(reason + xuvtop_advice)
    return chianti_core


class ChiantiRates(t.NamedTuple):
    """The rates of one ion from ChiantiPy, with the reason for each rate that ChiantiPy does not give."""

    # None if ChiantiPy gives no radiative rate
    total: np.ndarray | None
    no_radiative_reason: str
    no_dielectronic_reason: str


def chianti_total_rates(ch: t.Any, atomic_number: int, upperionstage: int, temperatures: np.ndarray) -> ChiantiRates:
    """Give the sum of the radiative and the dielectronic recombination rate of ChiantiPy at each temperature.

    The result has no rates if ChiantiPy gives no radiative rate, and it then gives the reason.
    ARTIS scales the cross sections of the lower ion to this number. A sum of zero from an absent
    file would therefore remove each cross section.

    ChiantiPy sets RrParams only when it finds the file of the radiative parameters. With no file,
    rrRate() gives an array of zeros. For a fit type that ChiantiPy does not know, RrParams is
    None, and rrRate() then fails. The function therefore tests RrParams before the call and
    after it. DrParams and drRate() do the same for the dielectronic parameters.

    A bare nucleus has no dielectronic recombination. For each other ion, a result with no
    dielectronic rate gives the reason, and its sum is the radiative rate only.

    The sum is not the rate of a .trparams file. CHIANTI has such a file of total recombination
    rates for fe_2 to fe_6, ni_3 and s_3. The CHIANTI routine recomb_rate.pro uses the file in
    place of the sum, and ChiantiPy does not read it. main() therefore reads the file with
    read_chianti_trparams(), and it calls this function only for an ion with no such file.
    """
    ion = ch.ion(f"{elsymbols[atomic_number].lower()}_{upperionstage}", temperature=temperatures)
    unknown_type = "ChiantiPy does not know the fit type of the {} recombination parameters"
    if getattr(ion, "RrParams", {}) is None:
        return ChiantiRates(None, unknown_type.format("radiative"), "")
    ion.rrRate()
    rrparams = getattr(ion, "RrParams", None)
    if rrparams is None:
        return ChiantiRates(None, "CHIANTI has no radiative recombination parameters", "")
    if rrparams.get("rrtype") not in chianti_rr_fit_types:
        return ChiantiRates(None, unknown_type.format("radiative"), "")
    # a copy, so the sum below does not change the array of the ion
    total = np.array(ion.RrRate["rate"], dtype=float)

    if getattr(ion, "DrParams", {}) is None:
        return ChiantiRates(total, "", unknown_type.format("dielectronic"))
    ion.drRate()
    total += np.asarray(ion.DrRate["rate"], dtype=float)
    if getattr(ion, "DrParams", None) is None and upperionstage != atomic_number + 1:
        return ChiantiRates(total, "", "CHIANTI has no dielectronic recombination parameters")
    return ChiantiRates(total, "", "")


# the fit types of the radiative parameters that ChiantiPy evaluates (Ion.rrRate())
chianti_rr_fit_types = (1, 2, 3)

# the largest atomic number of the CHIANTI database
max_chianti_atomic_number = 30


def write_rate_block(
    frecombrates: t.TextIO, atomic_number: int, upperionstage: int, arr_logT: np.ndarray, total: np.ndarray
) -> None:
    """Write the block of an ion with no Nahar file.

    The third column is the total recombination rate, the same as RRC(total) of the Nahar files, so
    it must include dielectronic recombination. The second column is RRC(low-n) of the Nahar files,
    which CHIANTI does not give.
    """
    frecombrates.write(f"{atomic_number} {upperionstage} {len(arr_logT)}\n")
    frecombrates.writelines(f"{logT:.1f} {-1.0} {rate}\n" for logT, rate in zip(arr_logT, total, strict=True))


def main():
    """Write recombrates.txt from the Nahar recombination rate files."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
        epilog=(
            "An ion with no Nahar file takes the CHIANTI rates if its atomic number is 30 or less. The program"
            " reads the CHIANTI file of total recombination rates (.trparams) of the ion, if the folder of the"
            " environment variable XUVTOP has one. Each other ion takes the sum of the radiative and the"
            " dielectronic rate of ChiantiPy, which needs the chianti extra (uv sync --frozen --extra chianti)."
            " For each ion in recombrates.txt, the program prints the source in the terminal. recombrates.txt"
            " has no rates for an ion with an atomic number above 30 and no Nahar file, and ARTIS uses its own"
            " rates for it. The same applies to an ion for which CHIANTI has no radiative recombination"
            " parameters and no .trparams file."
        ),
    )
    # the same default as makeartisatomicfiles, relative to the working directory, so the two
    # scripts read and write one folder
    parser.add_argument(
        "-output_folder",
        "--output-folder",
        default="artis_files",
        type=Path,
        help="Folder of compositiondata.txt and the output file",
    )
    argcomplete.autocomplete(parser)
    args = parser.parse_args()
    artis_files_path = Path(args.output_folder)

    # the Nahar files are in no checkout of this repository. Without this line, an absent
    # directory sends every ion to CHIANTI and the output gives no sign of it
    naharpath = PYDIR.parent / "atomic-data-nahar"
    if naharpath.is_dir():
        print(f"Nahar data directory: {naharpath}")
    else:
        print(
            f"Nahar data directory {naharpath} not found. Each ion with an atomic number of"
            f" {max_chianti_atomic_number} or less takes its rates from CHIANTI, if CHIANTI has them."
        )

    dfcomposition = get_composition_data(artis_files_path / "compositiondata.txt")

    # the source of every ion comes first, so the program imports ChiantiPy only if an ion needs it
    naharsources: list[tuple[int, int, Path | None]] = []
    for Z, lowermost_ion_stage, uppermost_ion_stage in dfcomposition.select(
        "Z", "lowermost_ion_stage", "uppermost_ion_stage"
    ).iter_rows():
        atomic_number = int(Z)
        # naharpath starts at the repository, so the entry point finds the Nahar files from any
        # working directory
        naharsources.extend(
            (atomic_number, lowerionstage, find_nahar_file(naharpath, atomic_number, lowerionstage))
            for lowerionstage in range(int(lowermost_ion_stage), int(uppermost_ion_stage))
        )

    # CHIANTI holds the ions of Z <= 30 only, and ChiantiPy gives an error that names no ion for
    # another one. ARTIS keeps its own rate for an ion with no block in recombrates.txt.
    # A .trparams file comes before the ChiantiPy rates, as in the CHIANTI routine recomb_rate.pro.
    ionsources: list[tuple[int, int, Path | None, Path | None]] = []
    for atomic_number, lowerionstage, naharfilename in naharsources:
        if naharfilename is not None:
            ionsources.append((atomic_number, lowerionstage, naharfilename, None))
        elif atomic_number > max_chianti_atomic_number:
            print(
                f"WARNING: Z={atomic_number} {elsymbols[atomic_number]} ion stage {lowerionstage + 1} has no Nahar file"
                f" ({nahar_file_prefix(atomic_number, lowerionstage)}.rrc*.txt), and CHIANTI has no data above Z = 30."
                " recombrates.txt gives no rates for this ion."
            )
        else:
            trparamsfilename = find_chianti_trparams_file(atomic_number, lowerionstage + 1)
            ionsources.append((atomic_number, lowerionstage, None, trparamsfilename))

    firstchiantipyion = next(
        (
            f"Z={atomic_number} {elsymbols[atomic_number]} ion stage {lowerionstage + 1}"
            f" ({nahar_file_prefix(atomic_number, lowerionstage)}.rrc*.txt)"
            for atomic_number, lowerionstage, naharfilename, trparamsfilename in ionsources
            if naharfilename is None and trparamsfilename is None
        ),
        None,
    )
    try:
        ch = import_chianti_core(firstchiantipyion) if firstchiantipyion is not None else None
    except ValueError as error:
        parser.error(str(error))

    # the earlier recombrates.txt stays if a reader or ChiantiPy fails
    ions_without_rate: dict[str, list[str]] = {}
    ions_without_dielectronic_rate: list[str] = []
    sourcecounts = {"Nahar files": 0, "CHIANTI .trparams files": 0, "ChiantiPy": 0}
    # the grid of log10(T) for each ion with no Nahar file
    arr_logT_e = np.arange(1.0, 9.1, 0.1)
    with open_for_atomic_write(artis_files_path / "recombrates.txt") as frecombrates:
        for atomic_number, lowerionstage, naharfilename, trparamsfilename in ionsources:
            upperionstage = lowerionstage + 1
            print(f"Z={atomic_number} {elsymbols[atomic_number]} {upperionstage}->{lowerionstage}")
            ionname = f"Z={atomic_number} {elsymbols[atomic_number]} ion stage {upperionstage}"

            if naharfilename is not None:
                print(f"  source: Nahar file {naharfilename}")
                recombrates = read_nahar_rrcfile(naharfilename)
                frecombrates.write(f"{atomic_number} {upperionstage} {len(recombrates)}\n")
                frecombrates.writelines(f"{row.logT} {row.RRC_low_n} {row.RRC_total}\n" for row in recombrates)
                sourcecounts["Nahar files"] += 1
            elif trparamsfilename is not None:
                print(f"  source: {trparamsfilename}, the CHIANTI file of total recombination rates")
                table = read_chianti_trparams(trparamsfilename)
                for commentline in table.comment:
                    print(f"    {to_ascii(commentline)}")
                covered_logT, total = interpolate_total_rates(table, arr_logT_e)
                tablerange = f"from {table.temperatures[0]:.4e} K to {table.temperatures[-1]:.4e} K"
                # ARTIS needs a row at RECOMBCALIBRATION_T_ELEC, or a row on each side of it. That
                # temperature is a build option of ARTIS, which this program cannot read.
                if len(covered_logT) == 0:
                    msg = (
                        f"{trparamsfilename} gives rates {tablerange} only, and no temperature of the grid is in"
                        " that range"
                    )
                    raise ValueError(msg)
                if len(covered_logT) < len(arr_logT_e):
                    print(
                        f"WARNING: {trparamsfilename.name} gives rates {tablerange} only. recombrates.txt has no"
                        f" rates for {ionname} at {len(arr_logT_e) - len(covered_logT)} temperatures of the grid."
                        f" The block has rows from 10^{covered_logT[0]:.1f} K to 10^{covered_logT[-1]:.1f} K."
                        " ARTIS stops for this ion if RECOMBCALIBRATION_T_ELEC is outside that range."
                    )
                write_rate_block(frecombrates, atomic_number, upperionstage, covered_logT, total)
                sourcecounts["CHIANTI .trparams files"] += 1
            else:
                if ch is None:
                    # import_chianti_core() ran for the first ion with no file, so this cannot occur
                    msg = "ChiantiPy is not imported, but an ion needs its rates"
                    raise RuntimeError(msg)
                rates = chianti_total_rates(ch, atomic_number, upperionstage, 10**arr_logT_e)
                if rates.total is None:
                    print(
                        f"WARNING: {rates.no_radiative_reason} for {ionname}."
                        " recombrates.txt gives no rates for this ion."
                    )
                    ions_without_rate.setdefault(rates.no_radiative_reason, []).append(ionname)
                    continue
                ratekind = (
                    "the radiative rate only"
                    if rates.no_dielectronic_reason
                    else "the sum of the radiative and the dielectronic rate"
                )
                print(f"  source: ChiantiPy, {ratekind}")
                if rates.no_dielectronic_reason:
                    print(
                        f"WARNING: {rates.no_dielectronic_reason} for {ionname}."
                        " Its rate in recombrates.txt is the radiative rate only."
                    )
                    ions_without_dielectronic_rate.append(ionname)
                write_rate_block(frecombrates, atomic_number, upperionstage, arr_logT_e, rates.total)
                sourcecounts["ChiantiPy"] += 1

    print(
        "Count of the ions from each source: "
        + ", ".join(f"{count} from {name}" for name, count in sourcecounts.items())
    )

    # an absent file is a fault of the database, and an unknown fit type is a limit of the ChiantiPy release
    advice = "Check that the CHIANTI database is complete, and that ChiantiPy can read this release of it."
    for reason, ionnames in ions_without_rate.items():
        print(
            f"WARNING: {len(ionnames)} ions have no rates in recombrates.txt. {reason} for them:"
            f" {', '.join(ionnames)}. {advice}"
        )
    if ions_without_dielectronic_rate:
        print(
            f"WARNING: {len(ions_without_dielectronic_rate)} ions have the radiative rate only in recombrates.txt,"
            f" because ChiantiPy gives no dielectronic rate for them: {', '.join(ions_without_dielectronic_rate)}."
            f" {advice}"
        )


if __name__ == "__main__":
    main()
