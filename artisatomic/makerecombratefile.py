#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Write recombrates.txt from the Nahar total recombination rate files."""

import argparse
import importlib
import re
import typing as t
from pathlib import Path

import argcomplete
import numpy as np
from artistools.atomic import get_composition_data

from artisatomic.base import elsymbols
from artisatomic.base import open_for_atomic_write
from artisatomic.base import PYDIR


class RecombRow(t.NamedTuple):
    """One row of a Nahar .rrc total recombination rate table."""

    logT: float  # ruff: ignore[mixed-case-variable-in-class-scope]  # the name matches the Nahar header
    RRC_low_n: float
    RRC_total: float


def read_nahar_rrcfile(filename) -> list[RecombRow]:
    """Read a Nahar total recombination rate file (.rrc) as a table of temperature and rate."""
    print(f"  reading {filename}")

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


def import_chianti_core(firstion: str) -> t.Any:
    """Import ChiantiPy.core, and name the missing module if the import fails.

    The import is not at the top of the file. ChiantiPy takes 0.6 s to import and writes four
    warning lines. A run with a Nahar file for every ion never calls this function.

    ChiantiPy is in the optional chianti extra, so a checkout without that extra has no module
    to resolve. import_module() keeps the checkers away from the name. A plain import statement
    needs a suppression comment, and pyrefly then reports that comment as unused when the extra
    is present.

    ChiantiPy imports matplotlib and scipy at module level, so err.name names the module that is
    absent. firstion names the first ion that has no Nahar file.
    """
    try:
        return importlib.import_module("ChiantiPy.core")
    except ModuleNotFoundError as err:
        msg = (
            f"No Nahar file for {firstion}, so the rates come from Chianti. The module"
            f" {err.name} is not installed. Install the chianti extra:"
            " uv sync --frozen --extra chianti"
        )
        raise ModuleNotFoundError(msg) from err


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
    rates for fe_2 to fe_6, ni_3 and s_3, and ChiantiPy does not read it.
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


def main():
    """Write recombrates.txt from the Nahar recombination rate files."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
        epilog=(
            "The program reads compositiondata.txt in the output folder. Run makeartisatomicfiles before this"
            " program. An ion with no Nahar file takes the ChiantiPy rates if its atomic number is 30 or less."
            " The ChiantiPy rates need the chianti extra (uv sync --frozen --extra chianti). recombrates.txt has"
            " no rates for each other ion with no Nahar file, and ARTIS then uses its own rates for that ion. The"
            " same applies to an ion for which CHIANTI has no radiative recombination parameters."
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
    # directory sends every ion to Chianti and the output gives no sign of it
    naharpath = PYDIR.parent / "atomic-data-nahar"
    if naharpath.is_dir():
        print(f"Nahar data directory: {naharpath}")
    else:
        print(
            f"Nahar data directory {naharpath} not found. Each ion with an atomic number of"
            f" {max_chianti_atomic_number} or less takes its rates from Chianti, if Chianti has them."
        )

    dfcomposition = get_composition_data(artis_files_path / "compositiondata.txt")

    # the source of every ion comes first, so the program imports ChiantiPy only if an ion needs it
    ionsources: list[tuple[int, int, Path | None]] = []
    for Z, lowermost_ion_stage, uppermost_ion_stage in dfcomposition.select(
        "Z", "lowermost_ion_stage", "uppermost_ion_stage"
    ).iter_rows():
        atomic_number = int(Z)
        # naharpath starts at the repository, so the entry point finds the Nahar files from any
        # working directory
        ionsources.extend(
            (atomic_number, lowerionstage, find_nahar_file(naharpath, atomic_number, lowerionstage))
            for lowerionstage in range(int(lowermost_ion_stage), int(uppermost_ion_stage))
        )

    # CHIANTI holds the ions of Z <= 30 only, and ChiantiPy gives an error that names no ion for
    # another one. ARTIS keeps its own rate for an ion with no block in recombrates.txt.
    for atomic_number, lowerionstage, naharfilename in ionsources:
        if naharfilename is None and atomic_number > max_chianti_atomic_number:
            print(
                f"WARNING: Z={atomic_number} {elsymbols[atomic_number]} ion stage {lowerionstage + 1} has no Nahar file"
                f" ({nahar_file_prefix(atomic_number, lowerionstage)}.rrc*.txt), and CHIANTI has no data above Z = 30."
                " recombrates.txt gives no rates for this ion."
            )
    ionsources = [source for source in ionsources if source[2] is not None or source[0] <= max_chianti_atomic_number]

    firstchiantiion = next(
        (
            f"Z={atomic_number} {elsymbols[atomic_number]} ion stage {lowerionstage + 1}"
            f" ({nahar_file_prefix(atomic_number, lowerionstage)}.rrc*.txt)"
            for atomic_number, lowerionstage, naharfilename in ionsources
            if naharfilename is None
        ),
        None,
    )
    ch = import_chianti_core(firstchiantiion) if firstchiantiion is not None else None

    # the earlier recombrates.txt stays if a reader or Chianti fails
    ions_without_rate: dict[str, list[str]] = {}
    ions_without_dielectronic_rate: list[str] = []
    with open_for_atomic_write(artis_files_path / "recombrates.txt") as frecombrates:
        for atomic_number, lowerionstage, naharfilename in ionsources:
            upperionstage = lowerionstage + 1
            print(f"Z={atomic_number} {elsymbols[atomic_number]} {upperionstage}->{lowerionstage}")

            if naharfilename is not None:
                recombrates = read_nahar_rrcfile(naharfilename)
                frecombrates.write(f"{atomic_number} {upperionstage} {len(recombrates)}\n")
                frecombrates.writelines(f"{row.logT} {row.RRC_low_n} {row.RRC_total}\n" for row in recombrates)
            else:
                if ch is None:
                    # import_chianti_core() ran for the first ion with no Nahar file, so this cannot occur
                    msg = "ChiantiPy is not imported, but an ion needs its rates"
                    raise RuntimeError(msg)
                print("  source: Chianti")
                arr_logT_e = np.arange(1.0, 9.1, 0.1)
                rates = chianti_total_rates(ch, atomic_number, upperionstage, 10**arr_logT_e)
                ionname = f"Z={atomic_number} {elsymbols[atomic_number]} ion stage {upperionstage}"
                if rates.total is None:
                    print(
                        f"WARNING: {rates.no_radiative_reason} for {ionname}."
                        " recombrates.txt gives no rates for this ion."
                    )
                    ions_without_rate.setdefault(rates.no_radiative_reason, []).append(ionname)
                    continue
                if rates.no_dielectronic_reason:
                    print(
                        f"WARNING: {rates.no_dielectronic_reason} for {ionname}."
                        " Its rate in recombrates.txt is the radiative rate only."
                    )
                    ions_without_dielectronic_rate.append(ionname)
                frecombrates.write(f"{atomic_number} {upperionstage} {len(arr_logT_e)}\n")
                # the third column is the total recombination rate, the same as RRC(total) of
                # the Nahar files above, so the sum must include dielectronic recombination
                frecombrates.writelines(
                    f"{logT_e:.1f} {-1.0} {total}\n" for logT_e, total in zip(arr_logT_e, rates.total, strict=True)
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
