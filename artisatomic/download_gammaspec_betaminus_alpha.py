#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Download the NuDat3 decay tables of the NNDC and write gamma spectra for ARTIS.

The nuclides are those of betaminusdecays.txt and alphadecays.txt, and scandium-44.
"""

import argparse
import io
import math
from pathlib import Path

import argcomplete
import artistools as at
import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from artisatomic.base import elsymbols
from artisatomic.base import open_for_atomic_write
from artisatomic.base import PYDIR

# ARTIS gives these nuclides hard-coded decay data in decay.cc, so they are in neither decay file.
# Their gamma energy comes only from the gamma spectrum.
nuclides_with_artis_hardcoded_decay_data = ((21, 44),)

colreplacements = {
    "Rad Int.": "intensity",
    "Rad Ene.": "radiationenergy_kev",
    "Rad subtype": "radsubtype",
    "Par. Elevel": "parent_elevel",
    "Dec Mode": "decaymode",
    "T1/2 (num)": "halflife_s",
}


nudat_header = (
    "A  	Element	Z  	N  	Par. Elevel	Unc. 	JPi       	Dec Mode	T1/2 (txt)    	T1/2 (num)       "
    " 	Daughter	Radiation	Rad subtype 	Rad Ene.  	Unc       	EP Ene.   	Unc       	Rad Int.  	Unc      "
    " 	Dose        	Unc"
)


class IncompleteTableError(ValueError):
    """The NuDat response does not hold a complete table, so the script must not use a part of it."""


def nudat_value(column: str) -> pl.Expr:
    """Give a text column of the NuDat table, with a null for a field that gives no value.

    Such a field is blank, or it holds only asterisks. NuDat pads a blank field with spaces,
    which read_nudat_table() removes before this. NuDat writes asterisks for a value that
    does not fit its field.
    """
    text = pl.col(column)
    return pl.when(~text.str.contains(r"^\**$")).then(text).alias(column)


def nudat_float(column: str) -> pl.Expr:
    """Give a column of the NuDat table as a float, with a null for a field that gives no value.

    A null keeps "no value" apart from zero (nudat_value()).
    """
    return nudat_value(column).cast(pl.Float64)


def read_nudat_table(textdata: str, strnuclide: str) -> pl.DataFrame | None:
    """Read the decay table of a NuDat response, or give None if the response holds no table.

    The table is between <pre> and </pre>. A response that stops before </pre> holds a part of
    the table, and the function then raises IncompleteTableError. Without that check, the rows
    of the part would replace a complete spectrum of an earlier run.

    A parent level that is blank or asterisks is an unknown level, and it becomes a null. It is
    not the ground level.
    """
    startindex = textdata.find("<pre>")
    if startindex < 0:
        return None
    startindex += len("<pre>")
    endindex = textdata.find("</pre>", startindex)
    if endindex < 0:
        msg = f"The NuDat response of {strnuclide} stops before the end of its table"
        raise IncompleteTableError(msg)

    strtable = textdata[startindex:endindex].strip()
    strheader = strtable.split("\n", maxsplit=1)[0].strip()
    if strheader != nudat_header:
        msg = f"The NuDat table of {strnuclide} has a header that the script does not know: {strheader}"
        raise ValueError(msg)

    # each column as text: a field of asterisks in a column of numbers must not change the type
    dfnuclide = pl.read_csv(io.StringIO(strtable), separator="\t", infer_schema=False)

    newcols: list[str] = []
    for rawcolname in dfnuclide.columns:
        colname = rawcolname.strip()
        if colname.startswith("Unc"):
            colname = f"{newcols[-1]} (Unc)"
        if colname in colreplacements:
            colname = colreplacements[colname]
        newcols.append(colname)
    dfnuclide.columns = newcols
    return (
        dfnuclide.with_columns(pl.col(pl.Utf8).str.strip_chars())
        .with_columns(nudat_value("parent_elevel"))
        .with_columns(
            normalise_parent_elevel(),
            nudat_float("radiationenergy_kev"),
            nudat_float("intensity"),
            nudat_float("halflife_s"),
        )
    )


def normalise_parent_elevel() -> pl.Expr:
    """Give every spelling of a zero parent level ("0", "0.0", "0.00") the one value "0".

    Then the lines of the ground level form one group in main(), and not two groups that each
    rewrite the file. A blank or non-numeric level stays as it is, and so does every other level:
    "10.05" contains "0.0" but is not the ground level.
    """
    return (
        pl.when(pl.col("parent_elevel").cast(pl.Float64, strict=False) == 0.0)
        .then(pl.lit("0"))
        .otherwise(pl.col("parent_elevel"))
        .alias("parent_elevel")
    )


def main():
    """Fetch a NuDat3 decay table for each nuclide in betaminusdecays.txt and alphadecays.txt.

    It also fetches the table of each nuclide in nuclides_with_artis_hardcoded_decay_data.
    The script reads the two files from the folder of the option -decaydatafolder. The default is
    the artistools data directory, whose files can be older than the files of ARTIS. It skips a beta-minus row
    with Q <= 0 or with no positive lifetime, and an alpha row with no positive half-life. It
    stops if the beta-minus file then gives a nuclide more than one time. If the alpha file gives
    a nuclide more than one time, the script uses the last row of that nuclide. It
    writes the gamma lines of the ground-level decay of each nuclide to
    artis_files/data/gamma_<nuclide>.txt under the repository root. If the ground level gives no
    gamma line for the file, the script writes no file and deletes the file of an earlier run. The
    file of an earlier run stays if NuDat gives no table, an incomplete table, or no ground level
    for the nuclide. It also stays if a gamma line of the ground level has no energy or no
    intensity. A parent level that NuDat gives as unknown is not the ground level. At its end, the
    script names each nuclide whose gamma energy differs by more than 10 % from the decay file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-decaydatafolder",
        "--decaydatafolder",
        type=Path,
        help=(
            "Folder that holds betaminusdecays.txt and alphadecays.txt, for example the data folder of an ARTIS"
            " checkout. The default is the data folder of artistools. Its files can be older than the files of"
            " ARTIS. The command requests the nuclides of the two files and scandium-44."
        ),
    )
    argcomplete.autocomplete(parser)
    args = parser.parse_args()
    decaydatafolder = args.decaydatafolder if args.decaydatafolder is not None else at.get_path("datadir")
    print(f"The nuclides are scandium-44 and those of betaminusdecays.txt and alphadecays.txt in {decaydatafolder}")
    outfolder = PYDIR.parent / "artis_files" / "data"
    outfolder.mkdir(parents=True, exist_ok=True)

    dfbetaminus = (
        pl.read_csv(
            decaydatafolder / "betaminusdecays.txt",
            separator=" ",
            comment_prefix="#",
            has_header=False,
            new_columns=["A", "Z", "Q[MeV]", "E_gamma[MeV]", "E_elec[MeV]", "E_neutrino[MeV]", "tau[s]"],
        )
        .filter(pl.col("Q[MeV]") > 0.0)
        .filter(pl.col("tau[s]") > 0.0)
    )

    if dfbetaminus.height != dfbetaminus.unique(("Z", "A")).height:
        msg = "The beta minus table holds a nuclide more than one time."
        raise ValueError(msg)

    dfalpha = (
        pl.read_csv(
            decaydatafolder / "alphadecays.txt",
            separator=" ",
            comment_prefix="#",
            has_header=False,
            new_columns=[
                "A",
                "Z",
                "branch_alpha",
                "branch_beta",
                "halflife_s",
                "Q_total_alphadec[MeV]",
                "Q_total_betadec[MeV]",
                "E_alpha[MeV]",
                "E_gamma[MeV]",
                "E_beta[MeV]",
            ],
        )
        .filter(pl.col("halflife_s") > 0.0)
        .unique(("Z", "A"), keep="last", maintain_order=True)
    )

    # a set: the script downloads a nuclide in both lists once
    nuclist = sorted(
        set(dfbetaminus.select(["Z", "A"]).iter_rows())
        | set(dfalpha.select(["Z", "A"]).iter_rows())
        | set(nuclides_with_artis_hardcoded_decay_data)
    )
    # one session for the whole run, and a retry on a transient failure. Then one 5xx or a
    # dropped connection does not end the run after N nuclides.
    nuclides_without_table: list[str] = []
    nuclides_with_incomplete_table: list[str] = []
    nuclides_with_unknown_line: list[str] = []
    nuclides_without_groundlevel: list[str] = []
    nuclides_with_other_e_gamma: list[str] = []
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))),
        )
        for z, a in nuclist:
            strnuclide = elsymbols[z].lower() + str(a)
            nucoutfilepath = outfolder / f"gamma_{strnuclide}.txt"
            print(f"\n(Z={z}) {strnuclide}")

            url = f"https://www.nndc.bnl.gov/nudat3/decaysearchdirect.jsp?nuc={strnuclide}&unc=standard&out=file"
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36"
            }
            # a timeout, so a stalled connection stops the run and does not hold it forever. A status
            # check, so the script does not parse an error page as a table.
            with session.get(url, headers=headers, timeout=120) as response:
                response.raise_for_status()
                textdata = response.text
                try:
                    dfnuclide = read_nudat_table(textdata, strnuclide)
                except IncompleteTableError as error:
                    print(f"  {error}")
                    nuclides_with_incomplete_table.append(strnuclide)
                    continue
                if dfnuclide is None:
                    print(f"  NuDat returned no table data from {url}")
                    nuclides_without_table.append(strnuclide)
                    continue
                unknownlevelrows = dfnuclide.filter(pl.col("parent_elevel").is_null()).height
                if unknownlevelrows:
                    print(f"  {unknownlevelrows} rows have an unknown parent level, which is not the ground level")

                found_groundlevel = False
                for (parelevel,), dfdecay in dfnuclide.group_by("parent_elevel"):
                    # normalise_parent_elevel() gave every spelling of the ground level this one
                    # value. A blank level (null) or a non-numeric one is not the ground level.
                    is_groundlevel = parelevel == "0"
                    print(f"  parent_Elevel: {parelevel} is_groundlevel: {is_groundlevel}")
                    if not is_groundlevel:
                        continue

                    found_groundlevel = True

                    dfgammalines = dfdecay.filter(
                        (pl.col("Radiation") == "G")
                        # fill_null: an empty cell reads as null, and is_in() on a null drops the row
                        & pl.col("radsubtype").fill_null("").is_in(["", "Annihil."])
                    )
                    # A gamma line with no energy or no intensity cannot go into the file. The file
                    # would then lack a part of the gamma energy, and no message would show that.
                    unknownlines = dfgammalines.filter(
                        pl.col("radiationenergy_kev").is_null() | pl.col("intensity").is_null()
                    ).height
                    if unknownlines:
                        print(f"  ERROR! {unknownlines} gamma lines of the ground level have no energy or no intensity")
                        nuclides_with_unknown_line.append(strnuclide)
                        continue
                    dfgammadecays = dfgammalines.filter(pl.col("intensity") > 0.0)

                    maybedfbetaminusrow = dfbetaminus.filter(pl.col("Z") == z).filter(pl.col("A") == a)
                    maybedfalpharow = dfalpha.filter(pl.col("Z") == z).filter(pl.col("A") == a).limit(1)

                    nndc_halflife = None
                    if not dfgammadecays.is_empty():
                        nndc_halflife = dfgammadecays["halflife_s"].item(0)
                    if nndc_halflife is not None:
                        print(f"                     NNDC half-life: {nndc_halflife:7.1e} s")

                    if maybedfbetaminusrow.height > 0:
                        halflife = maybedfbetaminusrow["tau[s]"].item() * math.log(2)
                        strwarn = (
                            " WARNING!!!!!!"
                            if (nndc_halflife is not None and not math.isclose(nndc_halflife, halflife, rel_tol=0.1))
                            else ""
                        )
                        print(f"      betaminusdecays.txt half-life: {halflife:7.1e} s {strwarn}")

                    if maybedfalpharow.height > 0:
                        halflife = maybedfalpharow["halflife_s"].item()
                        strwarn = (
                            " WARNING!!!!!!"
                            if (nndc_halflife is not None and not math.isclose(nndc_halflife, halflife, rel_tol=0.1))
                            else ""
                        )
                        print(f"          alphadecays.txt half-life: {halflife:7.1e} s {strwarn}")

                    e_gamma = (dfgammadecays["radiationenergy_kev"] * dfgammadecays["intensity"] / 100.0).sum()
                    print(f"                   NNDC Egamma: {e_gamma:7.1f} keV")

                    if maybedfbetaminusrow.height > 0:
                        file_e_gamma = maybedfbetaminusrow["E_gamma[MeV]"].item() * 1000
                        strwarn = "" if math.isclose(e_gamma, file_e_gamma, rel_tol=0.1) else " WARNING!!!!!!"
                        print(f"    betaminusdecays.txt Egamma: {file_e_gamma:7.1f} keV {strwarn}")
                        if strwarn:
                            nuclides_with_other_e_gamma.append(strnuclide)

                    elif maybedfalpharow.height > 0:
                        file_e_gamma = maybedfalpharow["E_gamma[MeV]"].item() * 1000
                        strwarn = "" if math.isclose(e_gamma, file_e_gamma, rel_tol=0.1) else " WARNING!!!!!!"
                        print(f"        alphadecays.txt Egamma: {file_e_gamma:7.1f} keV {strwarn}")
                        if strwarn:
                            nuclides_with_other_e_gamma.append(strnuclide)

                    dfout = pl.DataFrame(
                        {
                            "energy_mev": dfgammadecays["radiationenergy_kev"] / 1000.0,
                            "intensity": dfgammadecays["intensity"] / 100.0,
                        }
                    ).sort("energy_mev")
                    # the file gives each intensity with 4 decimal places, so a weaker line would print as
                    # 0.0000 and carry no energy. A nuclide with only such lines then gets no file.
                    nweak = dfout.filter(pl.col("intensity") < 5e-5).height
                    if nweak:
                        print(
                            f"  {nweak} gamma lines have an intensity below 5e-5 per decay, so the file leaves them out"
                        )
                        dfout = dfout.filter(pl.col("intensity") >= 5e-5)
                    if len(dfout) > 0:
                        # a run that stops part way through leaves the previous file complete
                        with open_for_atomic_write(nucoutfilepath) as fout:
                            fout.write(f"{len(dfout)}\n")
                            for energy_mev, intensity in dfout[["energy_mev", "intensity"]].iter_rows():
                                fout.write(f"{energy_mev:5.3f}  {intensity:6.4f}\n")
                        print(f"Saved {nucoutfilepath.name}")
                    # a file of an earlier run would still give the lines that this run leaves out
                    elif nucoutfilepath.exists():
                        nucoutfilepath.unlink()
                        print(f"empty DataFrame, so the run removed the old {nucoutfilepath.name}")
                    else:
                        print("empty DataFrame")
                if not found_groundlevel:
                    print("  ERROR! the table has no ground level")
                    nuclides_without_groundlevel.append(strnuclide)

    # ARTIS takes the gamma energy of a nuclide from the sum of the lines of its gamma file, and not
    # from the decay file. A difference can be correct: the decay file can include the energy of X-ray
    # lines, which the gamma file does not hold. So the run does not stop.
    if nuclides_with_other_e_gamma:
        print(
            f"\nWARNING: The gamma energy of the NuDat lines differs by more than 10 % from the gamma energy of the"
            f" decay file for {len(nuclides_with_other_e_gamma)} nuclides: {', '.join(nuclides_with_other_e_gamma)}"
        )

    # a run that skipped a nuclide must not end with an exit code of 0 and a missing file
    problems = []
    if nuclides_without_table:
        problems.append(
            f"NuDat returned no table for {len(nuclides_without_table)} nuclides: {', '.join(nuclides_without_table)}"
        )
    if nuclides_with_incomplete_table:
        problems.append(
            f"NuDat returned an incomplete table for {len(nuclides_with_incomplete_table)} nuclides:"
            f" {', '.join(nuclides_with_incomplete_table)}"
        )
    if nuclides_with_unknown_line:
        problems.append(
            f"A gamma line of the ground level has no energy or no intensity for"
            f" {len(nuclides_with_unknown_line)} nuclides: {', '.join(nuclides_with_unknown_line)}"
        )
    if nuclides_without_groundlevel:
        problems.append(
            f"The NuDat table of {len(nuclides_without_groundlevel)} nuclides has no ground level:"
            f" {', '.join(nuclides_without_groundlevel)}"
        )
    if problems:
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    main()
