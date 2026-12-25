"""Read levels and transitions from the Kurucz gfall line lists (http://kurucz.harvard.edu/linelists/gfall/).

The reference for the line lists is Kurucz, R. L. (2017), Can. J. Phys., 95, 825-827,
doi:10.1139/cjp-2016-0794.
"""

import itertools
import re
import string
from pathlib import Path

import polars as pl

from artisatomic.base import breaks_deltaj_rule
from artisatomic.base import find_file_check_extension
from artisatomic.base import fixed_width_column
from artisatomic.base import gf_to_a_coefficient
from artisatomic.base import leveltuples_to_pldataframe
from artisatomic.base import log_and_print
from artisatomic.base import log_comment
from artisatomic.base import log_detail
from artisatomic.base import min_f_asserts_e1
from artisatomic.base import nist_ionization_energy_ev
from artisatomic.base import null_if_blank
from artisatomic.base import path_in_data_folder
from artisatomic.base import PYDIR
from artisatomic.base import scan_file_lines
from artisatomic.base import TESTMODE
from artisatomic.levelnames import lchars
from artisatomic.levelnames import split_count_and_n
from artisatomic.levelnames import subshell_capacity

kuruczfolder = PYDIR / ".." / "atomic-data-kurucz"
kuruczdatapath = kuruczfolder.resolve()
if TESTMODE:
    kuruczdatapath /= "test_sample"

# the "source:" line of the comment blocks in the output files (see Handler.description in iondata.py)
description = (
    "the Kurucz gfall line lists, http://kurucz.harvard.edu/linelists/gfall/. Kurucz, R. L. (2017), Can. J. Phys., 95,"
    " 825-827, doi:10.1139/cjp-2016-0794"
)


def parse_gfall(fname: str) -> pl.LazyFrame:
    """Parse one Kurucz gfall line list into a frame of transitions with their two levels.

    Each gfall row is a transition that carries both of its levels inline, in a fixed-width
    Fortran format. This function orders the two levels into lower/upper by energy, because the
    file lists them in an arbitrary order. A negative energy in the file means a predicted (not
    measured) level. The parser records that in a "predicted" column and keeps the magnitude.
    """
    # Code derived from the GFALL reader of carsus
    # https://github.com/tardis-sn/carsus/blob/master/carsus/io/kurucz/gfall.py
    gfall_fortran_format = (
        "F11.4,F7.3,F6.2,F12.3,F5.2,1X,A10,F12.3,F5.2,1X,"
        "A10,F6.2,F6.2,F6.2,A4,I2,I2,I3,F6.3,I3,F6.3,I5,I5,"
        "1X,I1,A1,1X,I1,A1,I1,A3,I5,I5,I6"
    )

    gfall_columns = [
        "wavelength_nm",
        "loggf",
        "z_dot_ioncharge",
        "energyabovegsinpercm_first",
        "j_first",
        "blank1",
        "label_first",
        "energyabovegsinpercm_second",
        "j_second",
        "blank2",
        "label_second",
        "log_gamma_rad",
        "log_gamma_stark",
        "log_gamma_vderwaals",
        "ref",
        "nlte_level_no_first",
        "nlte_level_no_second",
        "isotope",
        "log_f_hyperfine",
        "isotope2",
        "log_iso_abundance",
        "hyper_shift_first",
        "hyper_shift_second",
        "blank3",
        "hyperfine_f_first",
        "hyperfine_note_first",
        "blank4",
        "hyperfine_f_second",
        "hyperfine_note_second",
        "line_strength_class",
        "line_code",
        "lande_g_first",
        "lande_g_second",
        "isotopic_shift",
    ]
    number_match = re.compile(r"\d+(\.\d+)?")
    type_match = re.compile(r"[FIXA]")
    type_dict = {"F": pl.Float64, "I": pl.Int64, "X": pl.String, "A": pl.String}
    field_types = [type_dict[item] for item in number_match.sub("", gfall_fortran_format).split(",")]

    field_widths = list(map(int, re.sub(r"\.\d+", "", type_match.sub("", gfall_fortran_format)).split(",")))
    # each field starts after the fields before it, so the last width starts no field
    field_offsets = list(itertools.accumulate(field_widths[:-1], initial=0))

    # gfall08oct17 (and the 2016 and 2017 versions before it) writes the loggf of the Fe I line at
    # 448.8906 nm as "-1 72". The space is at the position of the decimal point of the F7.3 field.
    # The source of the line gives log gf = -1.72 (Den Hartog, E. A., Ruffoni, M. P., Lawler, J. E.,
    # Pickering, J. C., Lind, K., & Brewer, N. R. 2014, ApJS, 215, 23, doi:10.1088/0067-0049/215/2/23).
    # So the reader reads a space at that position, between two digits, as the decimal point. A Fortran
    # read ignores the space and gives -0.172, and gfallvac08oct17 has that value.
    loggf_offset, loggf_width = field_offsets[1], field_widths[1]
    loggf_text = pl.col("line").str.slice(loggf_offset, loggf_width)
    loggf_point_missing = loggf_text.str.contains(r"^..\d \d")
    loggf_point_repaired = (
        pl.when(loggf_point_missing)
        .then(loggf_text.str.slice(0, 3) + "." + loggf_text.str.slice(4))
        .otherwise(loggf_text)
        .str.strip_chars()
    )

    # read each line whole, then cut the fixed-width fields out of it
    gfall = scan_file_lines(fname).select(
        *(
            # a blank field, and a line too short to reach the field, both give a null
            null_if_blank(loggf_point_repaired if name == "loggf" else fixed_width_column(offset, width))
            .cast(dtype)
            .alias(name)
            for name, offset, width, dtype in zip(gfall_columns, field_offsets, field_widths, field_types, strict=True)
        ),
        loggf_point_missing=loggf_point_missing,
    )

    gfall = gfall.drop_nulls(["z_dot_ioncharge", "energyabovegsinpercm_first", "energyabovegsinpercm_second"])
    double_columns = [col.replace("_first", "") for col in gfall.collect_schema().names() if col.endswith("first")]

    # compare the magnitudes: a negative energy marks a predicted level, and the sign does not
    # order the levels
    first_is_lower = pl.col("energyabovegsinpercm_first").abs() < pl.col("energyabovegsinpercm_second").abs()
    gfall = gfall.with_columns(
        pl.when(first_is_lower).then(f"{column}_{then}").otherwise(f"{column}_{other}").alias(f"{column}_{side}")
        for side, then, other in (("lower", "first", "second"), ("upper", "second", "first"))
        for column in double_columns
    )

    # Clean labels. str.replace_all(), not Expr.replace(): the latter swaps whole values that
    # equal the literal string "\s+", so it cannot collapse the whitespace runs that pad the gfall
    # columns ('s4d  1D'). fill_null(""): a blank label parses to null, and a null is_in() result
    # makes filter() drop the row. The filter removes only the three pseudo-level labels.
    ignored_labels = ["AVERAGE", "ENERGIES", "CONTINUUM"]
    atomic_number = pl.col("z_dot_ioncharge").cast(pl.Int64)
    return gfall.with_columns(
        pl.col("label_lower").str.strip_chars().str.replace_all(r"\s+", " ").fill_null(""),
        pl.col("label_upper").str.strip_chars().str.replace_all(r"\s+", " ").fill_null(""),
        energyabovegsinpercm_lower_predicted=pl.col("energyabovegsinpercm_lower") < 0,
        energyabovegsinpercm_lower=pl.col("energyabovegsinpercm_lower").abs(),
        energyabovegsinpercm_upper_predicted=pl.col("energyabovegsinpercm_upper") < 0,
        energyabovegsinpercm_upper=pl.col("energyabovegsinpercm_upper").abs(),
        atomic_number=atomic_number,
        ion_charge=((pl.col("z_dot_ioncharge") - atomic_number) * 100).round().cast(pl.Int64),
    ).filter(
        (pl.col("label_lower").is_in(ignored_labels).not_()) & (pl.col("label_upper").is_in(ignored_labels).not_())
    )


def find_gfall(atomic_number: int, ion_charge: int) -> Path:
    """Locate one ion's Kurucz line list in the extendedatoms layout or the zztar layout.

    Raises FileNotFoundError if the ion has no file. get_ion_handlers() calls it to check the files
    of the built-in selection before the read starts.
    """
    stems = [
        kuruczdatapath / "extendedatoms" / f"gf{atomic_number:02d}{ion_charge:02d}.lines",
        kuruczdatapath / "extendedatoms" / f"gf{atomic_number:02d}{ion_charge:02d}z.lines",
        kuruczdatapath / "zztar" / f"gf{atomic_number:02d}{ion_charge:02d}.all",
    ]
    for stem in stems:
        path_gfall = find_file_check_extension(stem)
        if path_gfall is not None:
            return path_gfall

    msg = f"No Kurucz file for Z={atomic_number} ion_charge {ion_charge}."
    raise FileNotFoundError(msg)


# the LS term at the end of a level label, for example "3D" of "d5s a3D" or "3P" of "s4p *3P". An
# extendedatoms label can end with the number of the term, as in "B(1D)2F 2". A label has no clear
# term if a digit comes before the multiplicity (Na I "3s3P7s 24P"), or if a "?" follows the term.
label_term_regex = re.compile(rf"(?:^|\D)(\d)([{lchars}])(?: \d+)?$")

# the configuration part of a label, for example "s5p" (5s 5p), "d25s" (4d2 5s) or "4f"
label_configuration_regex = re.compile(r"\d*(?:[spdfgh]\d*)+")
orbital_l = {letter: l for l, letter in enumerate("spdfgh")}


def kurucz_label_parity(label: str) -> int | None:
    """Give the parity of a Kurucz level label: 1 for odd, 0 for even, or None if the label does not give it.

    A "*" in the term part marks an odd level. A label often leaves out the core electrons, as in
    Ne III "3s *3S" for 2p3 3s. So without a "*", the parity comes from the orbitals of the
    configuration part. A digit run between two orbitals can be the count of the first orbital and
    the n of the next one. For example, "p25s" can be p2 5s or p 25s. The function tries each
    reading, and it gives None if the readings give different parities.
    """
    configurationwords, term = label_words(label)
    if "*" in term:
        return 1
    if not term or not configurationwords:
        return None
    if any(label_configuration_regex.fullmatch(word) is None for word in configurationwords):
        return None
    parities = {0}
    # each word on its own: a digit run can join two orbitals only inside one word ("p25s")
    for word in configurationwords:
        orbitals = re.findall(r"([spdfgh])(\d*)", word)
        for index, (letter, digits) in enumerate(orbitals):
            l = orbital_l[letter]
            isnotlast = index < len(orbitals) - 1
            orbitalparities = set()
            for countlength in range(len(digits) + 1) if isnotlast else [len(digits)]:
                count = int(digits[:countlength]) if countlength > 0 else 1
                if digits[countlength:].startswith("0") or not 1 <= count <= subshell_capacity(l):
                    continue
                orbitalparities.add(count * l % 2)
            parities = {(a + b) % 2 for a in parities for b in orbitalparities}
    return parities.pop() if len(parities) == 1 else None


def label_words(label: str) -> tuple[list[str], str]:
    """Split a Kurucz level label into its configuration words and its term.

    The term is the last word, or the last two words where the last one is a number ("3P 2"). A
    label can give the configuration in more than one word, as Y I "5s2 5p z2P" does.
    """
    words = label.split()
    if len(words) < 2:
        return [], ""
    termstart = len(words) - 2 if len(words) > 2 and words[-1].isdigit() else len(words) - 1
    return words[:termstart], " ".join(words[termstart:])


def is_line_component() -> pl.Expr:
    """Give True for a gfall row that is an isotope or hyperfine component of a line."""
    fractions = [pl.col(column).fill_null(0.0) for column in ("log_f_hyperfine", "log_iso_abundance")]
    # a fraction of one gives a log of 0, so the isotope also marks a component
    return (pl.col("isotope").fill_null(0) != 0) | pl.any_horizontal(fraction != 0.0 for fraction in fractions)


def with_j_limits(dfgfall: pl.DataFrame, nelectrons: int) -> pl.DataFrame:
    """Add the columns twoj, twojmin, twojmax and possible for each side of the gfall rows.

    A level of an ion with an odd number of electrons has an odd 2J, and other levels have an even
    2J. Where the label ends with a clear LS term, J is also in the range |L - S| to L + S.
    twojmin and twojmax give that range, and they are null for a label with no clear term.
    possible is True where the J satisfies these limits.
    """
    columns: list[pl.Expr] = []
    for side in ("lower", "upper"):
        twoj = (2 * pl.col(f"j_{side}")).round().cast(pl.Int64)
        term = pl.col(f"label_{side}").str.extract_groups(label_term_regex.pattern)
        twos = term.struct.field("1").cast(pl.Int64, strict=False) - 1
        twol = 2 * term.struct.field("2").replace_strict(list(lchars), list(range(len(lchars))), default=None)
        columns += [
            twoj.alias(f"twoj_{side}"),
            (twol - twos).abs().alias(f"twojmin_{side}"),
            (twol + twos).alias(f"twojmax_{side}"),
        ]
    dfgfall = dfgfall.with_columns(columns)
    return dfgfall.with_columns(
        (
            (pl.col(f"twoj_{side}") % 2 == nelectrons % 2)
            & pl.col(f"twoj_{side}").is_between(f"twojmin_{side}", f"twojmax_{side}").fill_null(value=True)
        ).alias(f"possible_{side}")
        for side in ("lower", "upper")
    )


def lines_text(count: int) -> str:
    """Give "1 line" or "N lines"."""
    return f"{count:d} line" if count == 1 else f"{count:d} lines"


def assign_missing_j(dfgfall: pl.DataFrame, nelectrons: int, flog) -> pl.DataFrame:
    """Give a level its J where a gfall row gives J = 0.0 and the level cannot have J = 0.

    Such a J means that the row gives no J for the level. The key of a level holds its energy
    and J, so the row would make an extra level with g = 1. A J that is not 0.0 does not
    change, because a wrong label can also cause it.

    The function changes a row only if all of these conditions are true:
    - The row is a whole line, and not an isotope or hyperfine component.
    - The label of the level has a clear LS term.
    - The labels of the two levels give two different parities, so the line is an E1 line.
    - The J of the other level is reliable. A J of 0.0 is reliable only if another row also gives
      that level J = 0. That row must have a J other than 0.0 on its other level.
    - The file gives a level with the same energy and label for each J of the term that the delta J
      rule permits.

    If the rule permits one J, the level gets that J. If it permits more than one, the function
    divides the gf value of the line between those levels in proportion to g = 2J + 1. The sum of
    the gf values does not change. Sr II shows the need. The file gives 4f 2F J = 5/2 and
    7/2 at one energy, and J = 0.0 on the lines from 4f to nd.
    """
    sides = ("lower", "upper")
    dfgfall = with_j_limits(dfgfall.with_row_index("gfallrow"), nelectrons)
    targets = {
        side: (pl.col(f"j_{side}") == 0.0) & pl.col(f"possible_{side}").not_() & is_line_component().not_()
        for side in sides
    }
    if dfgfall.filter(pl.any_horizontal(targets.values())).is_empty():
        return dfgfall.select(pl.exclude("gfallrow", "^twoj.*$", "^possible_.*$"))

    labels = pl.concat([dfgfall["label_lower"], dfgfall["label_upper"]]).unique().to_list()
    parities = {label: kurucz_label_parity(label) for label in labels}
    dfgfall = dfgfall.with_columns(
        pl.col(f"label_{side}").replace_strict(parities, return_dtype=pl.Int64).alias(f"parity_{side}")
        for side in sides
    )
    known_levels = pl.concat(
        dfgfall.filter(pl.col(f"possible_{side}")).select(
            energy=pl.col(f"energyabovegsinpercm_{side}"), label=pl.col(f"label_{side}"), knownj=pl.col(f"j_{side}")
        )
        for side in sides
    ).unique()
    # the levels with J = 0 that a row gives together with a J other than 0.0 on its other level
    supported_zero_j = pl.concat(
        dfgfall.filter(
            (pl.col(f"j_{side}") == 0.0) & pl.col(f"possible_{side}") & (pl.col(f"j_{other}") != 0.0)
        ).select(energy=pl.col(f"energyabovegsinpercm_{side}"), label=pl.col(f"label_{side}"))
        for side, other in (sides, sides[::-1])
    ).unique()

    changes = []
    for side, other in (sides, sides[::-1]):
        rows = dfgfall.filter(
            targets[side] & pl.col(f"possible_{other}") & (pl.col(f"parity_{side}") != pl.col(f"parity_{other}"))
        ).select(
            "gfallrow",
            energy=pl.col(f"energyabovegsinpercm_{side}"),
            label=pl.col(f"label_{side}"),
            otherenergy=pl.col(f"energyabovegsinpercm_{other}"),
            otherlabel=pl.col(f"label_{other}"),
            otherj=pl.col(f"j_{other}"),
            knownj=pl.int_ranges(f"twojmin_{side}", pl.col(f"twojmax_{side}") + 1, step=2),
        )
        rows = pl.concat(
            [
                rows.filter(pl.col("otherj") != 0.0),
                rows.filter(pl.col("otherj") == 0.0).join(
                    supported_zero_j, left_on=["otherenergy", "otherlabel"], right_on=["energy", "label"], how="semi"
                ),
            ]
        )
        termj = (
            rows.explode("knownj")
            .with_columns(knownj=pl.col("knownj") / 2)
            .filter(breaks_deltaj_rule(pl.col("knownj"), pl.col("otherj")).not_())
            .join(known_levels.with_columns(given=pl.lit(value=True)), on=["energy", "label", "knownj"], how="left")
        )
        sidechanges = (
            termj.group_by("gfallrow")
            .agg(pl.col("knownj"), allgiven=pl.col("given").is_not_null().all())
            .filter(pl.col("allgiven") & (pl.col("knownj").list.len() > 0))
            .explode("knownj")
            .with_columns(
                weight=(2 * pl.col("knownj") + 1) / (2 * pl.col("knownj") + 1).sum().over("gfallrow"),
                side=pl.lit(side),
            )
            .select("gfallrow", "side", "knownj", "weight")
        )
        changes.append(sidechanges)
    dfchanges = pl.concat(changes)

    ndivided = dfchanges.filter(pl.col("weight") < 1.0)["gfallrow"].n_unique()
    nassigned = dfchanges["gfallrow"].n_unique() - ndivided
    dfgfall = dfgfall.join(dfchanges, on="gfallrow", how="left", maintain_order="left").with_columns(
        *(
            pl.when(pl.col("side") == side).then(pl.col("knownj")).otherwise(pl.col(f"j_{side}")).alias(f"j_{side}")
            for side in sides
        ),
        loggf=pl.col("loggf") + pl.col("weight").fill_null(1.0).log10(),
    )

    if nassigned > 0:
        log_comment(
            flog,
            ("adata", "transitiondata"),
            f"On {lines_text(nassigned)}, the file gives J = 0.0 for a level that cannot have J = 0. The LS term of"
            " the label and the delta J rule permit only one J. The reader gave the level that J.",
        )
    if ndivided > 0:
        log_comment(
            flog,
            ("adata", "transitiondata"),
            f"On {lines_text(ndivided)}, the file gives J = 0.0 for a level that cannot have J = 0. The LS term and"
            " the delta J rule permit more than one J, and the file gives a level for each one. The reader divided"
            " the gf value of the line between these levels in proportion to g = 2J + 1.",
        )
    return dfgfall.select(
        pl.exclude("gfallrow", "side", "knownj", "weight", "^twoj.*$", "^possible_.*$", "^parity_.*$")
    )


def round_j_to_half_integers(dfgfall: pl.DataFrame, nelectrons: int, flog) -> pl.DataFrame:
    """Round a J that is not a multiple of 1/2 to the nearest J that the ion can have.

    Two gfall files give such a J: Eu I "d6s a10D" at 13778.68 cm^-1 has J = 6.6, and one W II row
    gives "6p z6F" at 46493.43 cm^-1 J = 4.7. g = 2J + 1 is then not a whole number. A level of an
    ion with an odd count of electrons has an odd 2J, and other levels have an even 2J.
    """
    for side in ("lower", "upper"):
        twoj = 2 * pl.col(f"j_{side}")
        nothalf = (twoj - twoj.round()).abs() > 1e-6
        rows = dfgfall.filter(nothalf)
        if rows.is_empty():
            continue
        nearest = twoj.round()
        # the nearest 2J with the parity of the electron count
        allowed = (
            pl.when(nearest % 2 == nelectrons % 2)
            .then(nearest)
            .otherwise(pl.when(twoj > nearest).then(nearest + 1).otherwise(nearest - 1))
        )
        example = rows.select(f"label_{side}", f"energyabovegsinpercm_{side}", f"j_{side}").row(0)
        log_comment(
            flog,
            ("adata", "transitiondata"),
            f"WARNING: On {lines_text(rows.height)}, the file gives a J that is not a multiple of 1/2, for example"
            f" J = {example[2]} for '{example[0]}' at {example[1]} cm^-1. The reader rounds such a J to the"
            " nearest J that the ion can have.",
        )
        dfgfall = dfgfall.with_columns(
            pl.when(nothalf).then(allowed / 2).otherwise(pl.col(f"j_{side}")).alias(f"j_{side}")
        )
    return dfgfall


def drop_lines_of_a_second_ground_j(dfgfall: pl.DataFrame, flog) -> pl.DataFrame:
    """Keep one J for the levels at 0 cm^-1, and drop the lines that give another J there.

    A gfall row can give the ground level a wrong J. S I gives one line from "3p4 3P" at 0.000 cm^-1
    with J = 0 (3P0 is at 573.64 cm^-1), and Mg IV and Dy I have one such line each. The key of a
    level holds its energy and J, so such a row makes a second level at 0 cm^-1, and the sort can make
    it the first level of the ion. The J that most lines give at 0 cm^-1 stays.
    """
    groundj = pl.concat(
        dfgfall.filter(pl.col(f"energyabovegsinpercm_{side}") == 0.0).select(j=pl.col(f"j_{side}"))
        for side in ("lower", "upper")
    )
    jcounts = groundj["j"].value_counts(sort=True)
    if jcounts.height < 2:
        return dfgfall
    keptj = jcounts["j"][0]
    stray = ((pl.col("energyabovegsinpercm_lower") == 0.0) & (pl.col("j_lower") != keptj)) | (
        (pl.col("energyabovegsinpercm_upper") == 0.0) & (pl.col("j_upper") != keptj)
    )
    ndropped = dfgfall.filter(stray).height
    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"WARNING: The file gives the level at 0 cm^-1 with {jcounts.height:d} J values. The reader keeps J = {keptj},"
        f" which {lines_text(jcounts['count'][0])} give, and drops the {lines_text(ndropped)} with another J at 0 cm^-1.",
    )
    return dfgfall.filter(~stray)


def warn_impossible_j(dfgfall: pl.DataFrame, nelectrons: int, flog) -> None:
    """Log a warning for each level that keeps a J that it cannot have."""
    dfgfall = with_j_limits(dfgfall, nelectrons)
    keptlevels = (
        pl.concat(
            dfgfall.filter(pl.col(f"possible_{side}").not_()).select(
                energy=pl.col(f"energyabovegsinpercm_{side}"),
                j=pl.col(f"j_{side}"),
                label=pl.col(f"label_{side}"),
                parityok=pl.col(f"twoj_{side}") % 2 == nelectrons % 2,
            )
            for side in ("lower", "upper")
        )
        .unique()
        .sort("energy", "j", "label")
    )
    for row in keptlevels.iter_rows(named=True):
        reason = (
            "the LS term of the label cannot have this J"
            if row["parityok"]
            else f"a level of an ion with {nelectrons:d} electrons cannot have this J"
        )
        level = f"The file gives the level '{row['label']}' at {row['energy']} cm^-1"
        if row["j"] == 0.0:
            log_detail(
                flog,
                ("adata", "transitiondata"),
                "J = 0.0 kept",
                f"WARNING: {level} J = 0.0, but {reason}. J = 0.0 means that the line gives no J for the level."
                " The reader keeps J = 0.0, because the label and the line do not give a J that it can use.",
            )
        else:
            log_detail(
                flog,
                ("adata", "transitiondata"),
                "impossible J kept",
                f"WARNING: {level} a J of {row['j']}, but {reason}. A wrong label can also cause this. The reader"
                " changes only J = 0.0, so it keeps this J.",
            )


# a component level is at most this far from the level that it belongs to. In gfall08oct17, the
# energies of the components of one level spread over 0.6 cm^-1 at most (Li I 7f 2F7/2).
component_shift_tolerance_percm = 1.0


def combine_line_components(dfgfall: pl.DataFrame, flog) -> pl.DataFrame:
    """Combine the isotope and hyperfine components of each line into one line.

    gfall gives a component the gf value of the whole line. Two more fields give the log of its
    isotope fraction and the log of its hyperfine fraction. A component names its isotope. The
    level energies of a component include its isotope shift and its hyperfine shift. A negative
    energy there is a shift below the level, and not a predicted level. Without this function, each
    component is a full line between two sublevels of its own. ARTIS adds the A values of the
    transitions of a level pair, and it has no isotope or hyperfine levels.

    A component level gets the energy of the nearest level with the same label and J in the lines
    that are not split. That level must be near enough. The labels are not unique, so the label
    and J alone cannot identify a level. Each other group of component levels with the same label
    and J and near energies gets the mean energy of the group, weighted by gf.

    Some files give a line as a whole line and also as the components of one isotope. The function
    then keeps the whole line. It also drops a combined line between two sublevels of one level,
    because such a line joins a level to itself.
    """
    fractions = [pl.col(column).fill_null(0.0) for column in ("log_f_hyperfine", "log_iso_abundance")]
    is_component = is_line_component()
    components = dfgfall.filter(is_component)
    if components.is_empty():
        return dfgfall
    wholelines = dfgfall.filter(is_component.not_())

    components = components.with_row_index("componentrow").with_columns(
        gf=10 ** (pl.col("loggf") + pl.sum_horizontal(fractions))
    )
    sides = ("lower", "upper")
    occurrences = pl.concat(
        components.select(
            "componentrow",
            "gf",
            side=pl.lit(side),
            label=pl.col(f"label_{side}"),
            j=pl.col(f"j_{side}"),
            energyabs=pl.col(f"energyabovegsinpercm_{side}"),
            energy=pl.when(pl.col(f"energyabovegsinpercm_{side}_predicted"))
            .then(-pl.col(f"energyabovegsinpercm_{side}"))
            .otherwise(pl.col(f"energyabovegsinpercm_{side}")),
        )
        for side in sides
    )
    known_levels = pl.concat(
        wholelines.select(
            label=pl.col(f"label_{side}"), j=pl.col(f"j_{side}"), knownenergy=pl.col(f"energyabovegsinpercm_{side}")
        )
        for side in sides
    ).unique()

    matched = (
        occurrences.join(known_levels, on=["label", "j"], how="inner")
        .with_columns(distance=(pl.col("knownenergy") - pl.col("energyabs")).abs())
        .filter(pl.col("distance") <= component_shift_tolerance_percm)
        .sort("componentrow", "side", "distance", "knownenergy")
        .group_by("componentrow", "side", maintain_order=True)
        .agg(mergedenergy=pl.col("knownenergy").first())
    )
    unmatched = (
        occurrences.join(matched, on=["componentrow", "side"], how="anti")
        # the last two keys fix the order of the rows in the weighted mean below
        .sort("label", "j", "energy", "componentrow", "side")
        .with_columns(
            group=(
                (pl.col("label") != pl.col("label").shift())
                | (pl.col("j") != pl.col("j").shift())
                | (pl.col("energy") - pl.col("energy").shift() > component_shift_tolerance_percm)
            )
            .fill_null(value=True)
            .cum_sum()
        )
        .with_columns(
            # rounded to the precision of the energies in gfall (0.001 cm^-1)
            mergedenergy=((pl.col("energy") * pl.col("gf")).sum() / pl.col("gf").sum()).over("group").round(3).abs()
        )
        .select("componentrow", "side", "mergedenergy")
    )
    # The ground level is at 0 cm^-1. If no whole line gives it, the mean of its component levels
    # is a hyperfine shift above 0, so the lowest group of component levels gets 0.
    hasgroundline = not wholelines.filter(
        pl.any_horizontal(pl.col(f"energyabovegsinpercm_{side}") == 0.0 for side in sides)
    ).is_empty()
    lowestmerged = unmatched.select(pl.col("mergedenergy").min()).item()
    if not hasgroundline and lowestmerged is not None and lowestmerged <= component_shift_tolerance_percm:
        unmatched = unmatched.with_columns(
            mergedenergy=pl.when(pl.col("mergedenergy") == lowestmerged).then(0.0).otherwise(pl.col("mergedenergy"))
        )
    mergedenergies = pl.concat([matched, unmatched])
    for side in sides:
        components = components.drop(f"energyabovegsinpercm_{side}").join(
            mergedenergies.filter(pl.col("side") == side).select(
                "componentrow", pl.col("mergedenergy").alias(f"energyabovegsinpercm_{side}")
            ),
            on="componentrow",
            how="left",
            maintain_order="left",
        )

    # with the labels: the reader keeps two levels with the same energy and J but other labels
    linekey = [
        "energyabovegsinpercm_lower",
        "j_lower",
        "label_lower",
        "energyabovegsinpercm_upper",
        "j_upper",
        "label_upper",
    ]
    # each component carries the gf value of its whole line, so two lines between the same levels
    # stay two transitions, as two whole lines do
    combined = components.group_by("atomic_number", "ion_charge", *linekey, "loggf", maintain_order=True).agg(
        pl.col("gf").sum()
    )
    ncombined = combined.height
    combined = combined.filter(
        (pl.col("energyabovegsinpercm_lower") != pl.col("energyabovegsinpercm_upper"))
        | (pl.col("j_lower") != pl.col("j_upper"))
    )
    nselfline = ncombined - combined.height
    combined = combined.join(
        wholelines.select(*linekey, "loggf"), on=[*linekey, "loggf"], how="anti", maintain_order="left"
    )
    nrepeat = ncombined - nselfline - combined.height
    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"The reader combined {components.height:d} isotope and hyperfine components into {ncombined:d}"
        " lines. A component has the gf value of the whole line times its isotope fraction and its hyperfine"
        " fraction.",
    )
    if nrepeat > 0 or nselfline > 0:
        log_comment(
            flog,
            ("transitiondata",),
            f"The reader dropped {nrepeat:d} combined lines that the file also gives as a whole line, and"
            f" {nselfline:d} combined lines that join a level to itself.",
        )
    combined = combined.with_columns(
        loggf=pl.col("gf").log10(),
        energyabovegsinpercm_lower_predicted=pl.lit(value=False),
        energyabovegsinpercm_upper_predicted=pl.lit(value=False),
    )
    return pl.concat([wholelines, combined], how="diagonal_relaxed").select(wholelines.columns)


# Two energies of one label and J that are at most this far apart are one level. In gfall08oct17, most
# such pairs differ by 0.001 to 0.01 cm^-1 (two sources, or a rounded value). Y I gives 'd25s a4P'
# J = 0.5 at 15221.633 and at 15221.663 cm^-1.
level_energy_tolerance_percm = 0.05


def merge_levels_at_near_energies(dfgfall: pl.DataFrame, flog) -> pl.DataFrame:
    """Give one energy to a level that the lines give at two or more near energies.

    The key of a level holds its energy. gfall can give one level at energies that differ by a few
    0.001 cm^-1 in different lines. Without this function, such a level becomes two levels, each with
    the full statistical weight and a part of the lines.

    Energies with the same label and J are one level if each is at most level_energy_tolerance_percm
    above the energy before it. The level gets the energy that most lines give, and the lowest of
    these for equal counts. A level that the file gives at 0 cm^-1 keeps that energy, because the ion
    needs a level at 0. Two lines of such a level to one other level stay two transitions if their
    loggf values differ. All lines of a level pair follow this rule. A line can join one level to
    itself after the merge, and the function drops it. If the lower level of a line goes above its
    upper level, the function exchanges the two levels, as parse_gfall() orders them by energy.
    """
    sides = ("lower", "upper")
    energies = (
        pl.concat(
            dfgfall.select(
                label=pl.col(f"label_{side}"), j=pl.col(f"j_{side}"), energy=pl.col(f"energyabovegsinpercm_{side}")
            )
            for side in sides
        )
        # the join below does not match a null J, so a level with no J keeps its energies
        .filter(pl.col("j").is_not_null())
        .group_by("label", "j", "energy")
        .agg(nlines=pl.len())
        .sort("label", "j", "energy")
        .with_columns(
            # the file gives energies to 0.001 cm^-1, so a gap of 0.050 must not become 0.0500000000011
            group=(pl.col("energy").diff().round(6) > level_energy_tolerance_percm)
            .fill_null(value=False)
            .cum_sum()
            .over("label", "j")
        )
        .with_columns(
            mergedenergy=pl.col("energy")
            .sort_by(pl.col("energy") != 0.0, "nlines", "energy", descending=[False, True, False])
            .first()
            .over("label", "j", "group")
        )
        .filter(pl.col("energy") != pl.col("mergedenergy"))
    )
    if energies.is_empty():
        return dfgfall
    for side in sides:
        key = [f"label_{side}", f"j_{side}", f"energyabovegsinpercm_{side}"]
        dfgfall = (
            dfgfall.join(
                energies.drop("nlines", "group"),
                left_on=key,
                right_on=["label", "j", "energy"],
                how="left",
                maintain_order="left",
            )
            .with_columns(pl.coalesce("mergedenergy", key[2]).alias(key[2]))
            .drop("mergedenergy")
        )
    nlevels = energies.select("label", "j", "mergedenergy").n_unique()
    example = energies.row(0, named=True)
    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"The file gives {'1 level' if nlevels == 1 else f'{nlevels:d} levels'} at two or more energies, each"
        f" {level_energy_tolerance_percm:g} cm^-1 or less above the energy before it. The reader gives each such"
        f" level the energy that most lines give, and a level at 0 cm^-1 keeps that energy. For example,"
        f" {example['label']!r} J = {example['j']} at {example['energy']} cm^-1 gets {example['mergedenergy']} cm^-1.",
    )
    selfline = pl.all_horizontal(
        pl.col(f"{column}_lower") == pl.col(f"{column}_upper") for column in ("label", "j", "energyabovegsinpercm")
    ).fill_null(value=False)
    if nselfline := dfgfall.filter(selfline).height:
        dfgfall = dfgfall.filter(~selfline)
        log_comment(
            flog,
            ("transitiondata",),
            f"After the merge, the two levels of {lines_text(nselfline)} are the same level. The reader drops each"
            " such line.",
        )
    reversedline = pl.col("energyabovegsinpercm_lower") > pl.col("energyabovegsinpercm_upper")
    if nreversed := dfgfall.filter(reversedline).height:
        swap = {column: column.replace("_lower", "_upper") for column in dfgfall.columns if "_lower" in column}
        dfgfall = dfgfall.with_columns(
            pl.when(reversedline).then(pl.col(other)).otherwise(pl.col(column)).alias(column)
            for column, other in (swap | {upper: lower for lower, upper in swap.items()}).items()
        )
        log_comment(
            flog,
            ("transitiondata",),
            f"After the merge, the lower level of {lines_text(nreversed)} is above the upper level. The reader"
            " exchanges the two levels of each such line.",
        )
    return dfgfall


def with_level_label_keys(dfgfall: pl.DataFrame) -> pl.DataFrame:
    """Add a label key for each level. Two rows give the same level if the energy, J and label key are equal.

    Two labels at one energy and J are two levels only if they have lines of different loggf to the
    same level. Such a label is its own key. gfall also gives one level with two spellings of its
    label. Each line then has only one of the spellings, or gfall gives the line two times with
    equal loggf. A label of that type gets the key of the first label with its own key at that
    energy and J. It gets an empty key if no label there has its own key.
    """
    level = ["energy", "j"]
    partner = [*level, "partner_energy", "partner_j"]
    ends = pl.concat(
        [
            dfgfall.lazy().select(
                energy=pl.col(f"energyabovegsinpercm_{side}"),
                j=pl.col(f"j_{side}"),
                label=pl.col(f"label_{side}"),
                partner_energy=pl.col(f"energyabovegsinpercm_{other}"),
                partner_j=pl.col(f"j_{other}"),
                loggf=pl.col("loggf"),
            )
            for side, other in (("lower", "upper"), ("upper", "lower"))
        ]
    )
    keys = (
        ends.with_columns(
            shared=(pl.col("label").n_unique().over(partner) > 1) & (pl.col("loggf").n_unique().over(partner) > 1)
        )
        .group_by(*level, "label", maintain_order=True)
        .agg(ownkey=pl.col("shared").any())
        .select(
            *level,
            "label",
            labelkey=pl.when(pl.col("ownkey"))
            .then(pl.col("label"))
            .otherwise(pl.col("label").filter(pl.col("ownkey")).first().over(level))
            .fill_null(""),
        )
    )
    gfall = dfgfall.lazy()
    for side in ("lower", "upper"):
        gfall = gfall.join(
            keys.select(
                pl.col("energy").alias(f"energyabovegsinpercm_{side}"),
                pl.col("j").alias(f"j_{side}"),
                pl.col("label").alias(f"label_{side}"),
                pl.col("labelkey").alias(f"labelkey_{side}"),
            ),
            on=[f"energyabovegsinpercm_{side}", f"j_{side}", f"label_{side}"],
            how="left",
            maintain_order="left",
        )
    return gfall.collect()


def level_parities(dfgfall: pl.DataFrame) -> pl.DataFrame:
    """Give the parity of each level: 1 for odd, 0 for even, or null for no clear parity.

    dfgfall has the gfall rows with the label key columns of with_level_label_keys(). The frame
    that the function gives has one row for each level. Its columns are parity and the key of a
    level (energyabovegsinpercm, j and labelkey).

    gfall can give one level with more than one spelling of its label. A level gets a parity only
    if kurucz_label_parity() gives the same parity for each of its labels. A label with no clear
    parity, or two labels with different parities, give a null. A null parity matches no other
    parity, so the parity of such a level makes none of its lines forbidden.

    kurucz_label_parity() reads the odd-parity mark "*" in the term, and for a label with no mark
    it reads the orbitals of the configuration. In a file with marks, the function accepts only
    an even parity from the orbitals.
    """
    levellabels = pl.concat(
        dfgfall.select(
            energyabovegsinpercm=pl.col(f"energyabovegsinpercm_{side}"),
            j=pl.col(f"j_{side}"),
            labelkey=pl.col(f"labelkey_{side}"),
            label=pl.col(f"label_{side}"),
        )
        for side in ("lower", "upper")
    ).unique(maintain_order=True)
    labels = levellabels["label"].unique().to_list()
    # Most files that mark an odd level with "*" mark each odd level. In such a file, an odd parity
    # from the orbitals of a label with no mark is often wrong. Such a label leaves out core
    # electrons. Ne I writes the even 2p5 3p as "3p". A few files mark some odd levels with "*" and
    # the others with a letter before the term, as W I "s6p z7F". Those other levels get a null.
    #
    # The reader reads the mark in the term of a label only. The "*" of the Y II label "*(2P)3D 93"
    # is not a mark of the level. Some labels have the mark in a different place, as Mo I "*47" and
    # Si III "s6h * H". Such a level gets a null parity, and its label does not make the file a
    # file with marks.
    hasmark = {label: "*" in label_words(label)[1] for label in labels}
    parities = {label: kurucz_label_parity(label) for label in labels}
    if any(hasmark.values()):
        parities = {label: None if parity == 1 and not hasmark[label] else parity for label, parity in parities.items()}
    labelparity = pl.col("label").replace_strict(parities, return_dtype=pl.Int64)
    return (
        levellabels.with_columns(labelparity=labelparity)
        .group_by("energyabovegsinpercm", "j", "labelkey", maintain_order=True)
        .agg(
            parity=pl.when(pl.col("labelparity").is_not_null().all() & (pl.col("labelparity").n_unique() == 1))
            .then(pl.col("labelparity").first())
            .otherwise(None)
        )
    )


def drop_parities_that_strong_lines_contradict(dflevels: pl.DataFrame, transitions: pl.DataFrame, flog) -> pl.DataFrame:
    """Give a null parity to the two levels of each line that contradicts their label parities.

    transitions has the columns lowerlevel, upperlevel and f, the absorption oscillator strength.
    Such a line has f above min_f_asserts_e1, obeys the delta J rule, and joins two levels of the
    same label parity. The function takes it as an electric dipole line, which changes the parity.
    One of the two labels then gives a wrong parity, and the line does not show which one.

    The labels of some ions leave out the core electrons, and gfall has some wrong odd-parity
    marks. O I writes the odd 2p3 3s as "3s", and Lu II marks the even 6s 7s as "s7s *3S". Without
    this step, the Laporte rule of add_level_ids_forbidden() makes such a strong line forbidden.

    A line that breaks the delta J rule is not an electric dipole line, so the function ignores it.
    gfall gives the electric quadrupole line of Hg II at 281.5 nm, from J = 1/2 to J = 5/2, a
    guessed f of 5.0e-4. Its two even levels keep their parity, which makes the line forbidden.

    A level with a correct label loses its parity also, if the label of its partner level is
    wrong. A wrong gf value has the same effect, if the line obeys the delta J rule. gfall gives
    the C II line from 4f 2F to 6h 2H at 645.5 nm a guessed f of 0.0125. Its two odd levels thus
    lose their parity.

    The test uses f and not A, because A is proportional to f divided by the square of the
    wavelength. Si I has an electric dipole line from "p3d 3F" to "10f 3G" with f = 3.5e-4 and
    A = 4.2e4 s^-1. The label "10f 3G" leaves out the 3p core. C IV has an electric quadrupole
    line from 2s 2S to 3d 2D with f = 1.8e-5 and A = 6.3e5 s^-1.
    """
    parityof = dict(zip(dflevels["levelid"].to_list(), dflevels["parity"].to_list(), strict=True))
    jof = dict(zip(dflevels["levelid"].to_list(), dflevels["j"].to_list(), strict=True))
    contradictions = transitions.with_columns(
        lowerparity=pl.col("lowerlevel").replace_strict(parityof, return_dtype=pl.Int64),
        upperparity=pl.col("upperlevel").replace_strict(parityof, return_dtype=pl.Int64),
        lowerj=pl.col("lowerlevel").replace_strict(jof, return_dtype=pl.Float64),
        upperj=pl.col("upperlevel").replace_strict(jof, return_dtype=pl.Float64),
    ).filter(
        (pl.col("f") > min_f_asserts_e1)
        & (pl.col("lowerparity") == pl.col("upperparity"))
        & ~breaks_deltaj_rule(pl.col("lowerj"), pl.col("upperj")).fill_null(False)
    )
    known = dflevels["parity"].is_not_null().sum()
    if contradictions.is_empty():
        log_comment(flog, ("transitiondata",), f"The labels give a parity to {known:d} of {dflevels.height:d} levels.")
        return dflevels
    levelids = pl.concat([contradictions["lowerlevel"], contradictions["upperlevel"]]).unique()
    log_comment(
        flog,
        ("transitiondata",),
        f"The labels give a parity to {known:d} of {dflevels.height:d} levels. The reader removed the parity of"
        f" {levelids.len():d} of them. It found {lines_text(contradictions.height)} with f above {min_f_asserts_e1:g}"
        " between two levels of the same label parity. The count has only lines that obey the delta J rule."
        " The reader takes such a line as an electric dipole line, which changes the parity, so it uses neither"
        " label.",
    )
    return dflevels.with_columns(
        parity=pl.when(pl.col("levelid").is_in(levelids.implode())).then(None).otherwise(pl.col("parity"))
    )


def read_levels_and_transitions(atomic_number: int, ion_stage: int, flog) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    """Read one ion from the Kurucz line lists.

    The files are transition lists, not level lists. So this function recovers the levels as the
    distinct lower and upper levels of every transition. The ionisation energy comes from NIST
    rather than the file.
    """
    ion_charge = ion_stage - 1

    log_and_print(flog, f"The Kurucz reader reads Z={atomic_number} ion_stage {ion_stage}.")

    path_gfall = find_gfall(atomic_number, ion_charge)
    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"The levels and the transitions come from {path_in_data_folder(path_gfall, kuruczfolder)}.",
    )

    gfall = parse_gfall(fname=str(path_gfall))
    column_renames = {
        "energyabovegsinpercm_{0}": "energyabovegsinpercm",
        "j_{0}": "j",
        "label_{0}": "label",
        "labelkey_{0}": "labelkey",
    }

    transition_columns = [
        "atomic_number",
        "ion_charge",
        "energyabovegsinpercm_lower",
        "j_lower",
        "energyabovegsinpercm_upper",
        "j_upper",
        "loggf",
        # for the J checks, the label keys, the parities and the level names. The final select drops them.
        "label_lower",
        "label_upper",
    ]
    # The levels and the transitions come from the same rows, so read those rows once. Each
    # collect() of the lazy frame reads and parses the file again, and the file can be 150 MB.
    # combine_line_components() needs the predicted flags and the isotope fields. The reader reads
    # no other field. gfall08oct17 writes F = 10 as "A" in the hyperfine F fields, so a read of
    # those fields stops the read of V I, Mn I, Co I and Nb I-II.
    dfgfall = gfall.select(
        [
            *transition_columns,
            "energyabovegsinpercm_lower_predicted",
            "energyabovegsinpercm_upper_predicted",
            "isotope",
            "log_f_hyperfine",
            "log_iso_abundance",
            "loggf_point_missing",
        ]
    ).collect()

    for row in dfgfall.filter(pl.col("loggf_point_missing")).iter_rows(named=True):
        log_detail(
            flog,
            ("transitiondata",),
            "loggf decimal point",
            f"The loggf field of the line between the levels at {row['energyabovegsinpercm_lower']} and"
            f" {row['energyabovegsinpercm_upper']} cm^-1 has a space in place of the decimal point. The reader"
            f" reads it as {row['loggf']}.",
        )
    dfgfall = dfgfall.drop("loggf_point_missing")

    # One file holds one ion. The atomic number and the ion charge both come from the file's
    # z_dot_ioncharge column, so a second ion changes one of them. This test reads the rows in
    # memory. A test on the lazy frame would read and parse the whole file again.
    if dfgfall.is_empty():
        msg = (
            f"{path_gfall} has no line between two levels that the reader can use. The reader ignores"
            " the levels with the labels AVERAGE, ENERGIES and CONTINUUM."
        )
        raise ValueError(msg)
    if dfgfall.select(pl.n_unique("atomic_number"), pl.n_unique("ion_charge")).row(0) != (1, 1):
        msg = f"Expected exactly one unique ion in file {path_gfall}, but found multiple"
        raise ValueError(msg)
    fileion = dfgfall.select(pl.first("atomic_number"), pl.first("ion_charge")).row(0)
    if fileion != (atomic_number, ion_stage - 1):
        msg = (
            f"{path_gfall} holds the lines of Z={fileion[0]} ion_stage={fileion[1] + 1}, and not of"
            f" Z={atomic_number} ion_stage={ion_stage}"
        )
        raise ValueError(msg)

    dfgfall = round_j_to_half_integers(dfgfall, atomic_number - ion_charge, flog)
    dfgfall = assign_missing_j(dfgfall, atomic_number - ion_charge, flog)
    dfgfall = combine_line_components(dfgfall, flog)
    dfgfall = merge_levels_at_near_energies(dfgfall, flog)
    dfgfall = drop_lines_of_a_second_ground_j(dfgfall, flog)
    warn_impossible_j(dfgfall, atomic_number - ion_charge, flog)
    gfall = with_level_label_keys(dfgfall).lazy()

    e_lower_levels = gfall.rename({key.format("lower"): value for key, value in column_renames.items()})
    e_upper_levels = gfall.rename({key.format("upper"): value for key, value in column_renames.items()})

    selected_columns = ["atomic_number", "ion_charge", "energyabovegsinpercm", "j", "label", "labelkey"]
    dflevels = (
        pl.concat([e_lower_levels.select(selected_columns), e_upper_levels.select(selected_columns)])
        # Equal energy and J do not identify one level. maintain_order makes two results the same in each run:
        # the label that stays for a level with two spellings, and the order of two levels at one energy and J.
        .unique(["energyabovegsinpercm", "j", "labelkey"], keep="first", maintain_order=True)
        .sort("energyabovegsinpercm", "j", maintain_order=True)
        .select(
            pl.col("energyabovegsinpercm"),
            pl.col("j"),
            pl.col("labelkey"),
            levelname=(
                pl.when(pl.col("labelkey").str.len_bytes() > 0).then(pl.col("labelkey")).otherwise(pl.col("label"))
                + ",enpercm="
                + pl.col("energyabovegsinpercm").cast(pl.Utf8)
                + ",j="
                + pl.col("j").cast(pl.String)
            ),
            g=2 * pl.col("j") + 1,
        )
        .collect()
    )
    dflevels = leveltuples_to_pldataframe(dflevels).join(
        level_parities(gfall.collect()),
        on=["energyabovegsinpercm", "j", "labelkey"],
        how="left",
        maintain_order="left",
    )
    # ARTIS takes the first level as the ground level. A hydrogenic ion has n-averaged levels with
    # the label AVERAGE, and the filter of parse_gfall() removes all lines of its ground level.
    lowestenergy = dflevels.select(pl.col("energyabovegsinpercm").min()).item()
    if lowestenergy != 0.0:
        msg = (
            f"The lowest level of {path_gfall} that the reader can use is at {lowestenergy} cm^-1 and not at 0."
            " The ion would have no ground level. The reader ignores the levels with the labels AVERAGE,"
            " ENERGIES and CONTINUUM."
        )
        raise ValueError(msg)
    log_and_print(flog, f"The reader got {len(dflevels):d} levels.")
    for names in (
        dflevels.group_by("energyabovegsinpercm", "j", maintain_order=True)
        .agg("levelname")
        .filter(pl.col("levelname").list.len() > 1)["levelname"]
    ):
        log_detail(
            flog,
            ("adata",),
            "separate levels at one energy and J",
            f"The levels {' and '.join(repr(name) for name in names)} have equal energy and J. They have lines of"
            " different loggf to the same level, so the reader keeps them as separate levels.",
        )

    transitions = (
        gfall.select(*transition_columns, "labelkey_lower", "labelkey_upper")
        # gfall lists some lines twice, once at the observed wavelength and once at the Ritz one.
        # Y II has one such pair at 241.7267 and 241.7308 nm, both with loggf = 0. ARTIS adds
        # the A values of two rows that share a level pair, so a repeat would double the line.
        #
        # A repeated row has the same level identities and strength. Sr III has distinct strengths for one level pair.
        .with_columns(gf=10 ** pl.col("loggf"))
        .join(
            dflevels.lazy().select(
                energyabovegsinpercm_lower=pl.col("energyabovegsinpercm"),
                j_lower=pl.col("j"),
                labelkey_lower=pl.col("labelkey"),
                levelid_lower=pl.col("levelid"),
            ),
            on=["energyabovegsinpercm_lower", "j_lower", "labelkey_lower"],
            how="left",
            # polars gives a join no defined row order without this. The unique() below keeps the
            # first of two duplicates, and the writer keeps tied rows in this order.
            maintain_order="left",
        )
        .join(
            dflevels.lazy().select(
                energyabovegsinpercm_upper=pl.col("energyabovegsinpercm"),
                j_upper=pl.col("j"),
                labelkey_upper=pl.col("labelkey"),
                levelid_upper=pl.col("levelid"),
            ),
            on=["energyabovegsinpercm_upper", "j_upper", "labelkey_upper"],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            # The vacuum wavelength in Angstrom from the level energies, not the wavelength field.
            # That field is an air wavelength above 200 nm, and gfall caps it at 999999.9999 nm.
            # Sr I has 102 lines at the cap, with A too large by up to 1.6e6.
            A=pl.col("gf")
            / (
                gf_to_a_coefficient
                * (2 * pl.col("j_upper") + 1)
                * (1e8 / (pl.col("energyabovegsinpercm_upper") - pl.col("energyabovegsinpercm_lower")).abs()).pow(2)
            )
        )
        .collect()
    )

    transitions_in = transitions.height
    transitions = transitions.unique(
        [
            "energyabovegsinpercm_lower",
            "j_lower",
            "energyabovegsinpercm_upper",
            "j_upper",
            "labelkey_lower",
            "labelkey_upper",
            "loggf",
        ],
        keep="first",
        maintain_order=True,
    )
    if transitions.height < transitions_in:
        log_comment(
            flog,
            ("transitiondata",),
            f"The reader dropped {lines_text(transitions_in - transitions.height)} that gfall lists more than one time.",
        )

    # the level ids follow a sort on (energy, J), but the file ordered its pair by energy alone.
    # So two levels of one energy can come out with the higher id first: order the ids.
    transitions = transitions.select(
        upperlevel=pl.max_horizontal("levelid_lower", "levelid_upper"),
        lowerlevel=pl.min_horizontal("levelid_lower", "levelid_upper"),
        A=pl.col("A"),
        # The g of gf is the g of the level of lower energy. The writer uses an f column, if it gets
        # one, in place of A for the delta J rule. The reader thus drops f after the parity test.
        f=pl.col("gf") / (2 * pl.col("j_lower") + 1),
    )

    log_and_print(flog, f"The reader got {len(transitions):d} transitions.")
    dflevels = drop_parities_that_strong_lines_contradict(dflevels, transitions, flog)
    transitions = transitions.drop("f")

    ionization_energy_in_ev = nist_ionization_energy_ev(atomic_number, ion_stage, flog)

    return ionization_energy_in_ev, dflevels.drop("labelkey"), transitions


def get_level_valence_n(levelname: str, nelectrons: int | None = None) -> int | None:
    """Principal quantum number of the valence electron, read from a Kurucz level label.

    nelectrons is the count of electrons of the ion. With it, the function finds a label that gives
    electron counts and no n (Co I "d7s2"), and an n that is a count read as n (Ca V "s2p4").
    iondata.py gives it, because the handler registry marks this parser as one that takes it.

    Returns None for a label that it cannot parse. The caller, match_hydrogenic_phixs(), then
    gives the level no estimate and writes a warning to the log file. A guessed n would give the
    level a cross section of the wrong size without a trace in the output.

    A label can end in a parent term ("6s6p*(3P*)"), an odd-parity mark ("*"), or a prime that
    marks a second series ("d5p'"). All come after the valence orbital, so the parser removes
    them before it reads the orbital.

    Kept separate from the other readers' versions. Each data source names its levels
    differently, so a shared parser would have to guess the convention of each name.
    """
    n = label_valence_n(levelname)
    if nelectrons is None:
        return n

    # The label of a level often gives no n at all, only the electron counts: Co I "d7s2" is
    # 3d7 4s2, and Co III "d7" is 3d7. The parser then reads a count as n. If the counts of the
    # configuration words sum to the electrons outside the noble gas core of the ion, the label
    # gives no n, and the valence orbital takes its lowest n outside the core.
    label = levelname.split(",", maxsplit=1)[0]
    configurationwords, _ = label_words(label)
    core = max(corecount for corecount in noble_gas_cores if corecount < nelectrons)
    countsonly = [re.fullmatch(r"(?:[spdfgh]\d*)+", word.rstrip("*'\"")) for word in configurationwords]
    if configurationwords and all(countsonly):
        orbitals = [orbital for word in configurationwords for orbital in re.findall(r"([spdfgh])(\d*)", word)]
        counts = [int(digits) if digits else 1 for _, digits in orbitals]
        # (n, l) of each orbital in this reading. A label gives its orbitals in the order of n, and
        # of l for one n. C I "p3s" is 2p 3s: its counts also sum to 4, but 2p then 2s is out of order.
        shells = [(lowest_n_outside_core(core, orbital_l[letter]), orbital_l[letter]) for letter, _ in orbitals]
        if (
            sum(counts) == nelectrons - core
            and all(count <= subshell_capacity(l) for (_, l), count in zip(shells, counts, strict=True))
            and all(first < second for first, second in itertools.pairwise(shells))
        ):
            return shells[-1][0]

    # an n below the lowest n of the orbital outside the core is a count that the parser read as n
    valenceletter = label_valence_letter(levelname)
    if n is not None and valenceletter in orbital_l and n < lowest_n_outside_core(core, orbital_l[valenceletter]):
        return None
    return n


# the electron counts of the noble gases, and the subshells that each one fills
noble_gas_cores = (0, 2, 10, 18, 36, 54, 86)
core_subshells = {
    0: (),
    2: ((1, 0),),
    10: ((1, 0), (2, 0), (2, 1)),
    18: ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1)),
    36: ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1)),
    54: ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1)),
    86: (
        (1, 0),
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        (3, 2),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 2),
        (6, 0),
        (6, 1),
    ),
}


def lowest_n_outside_core(core: int, l: int) -> int:
    """Give the lowest n of an orbital with angular momentum l that the noble gas core does not fill."""
    filled = core_subshells[core]
    return next(n for n in itertools.count(l + 1) if (n, l) not in filled)


def label_valence_word(levelname: str) -> str:
    """Give the last configuration word of a Kurucz level name, with no parent term and no mark at its end."""
    configurationwords, _ = label_words(levelname.split(",", maxsplit=1)[0])
    if not configurationwords:
        return ""
    word = configurationwords[-1]
    if word.endswith(")") and "(" in word:
        word = word[: word.rfind("(")]
    return word.rstrip("*'\"")


def label_valence_letter(levelname: str) -> str | None:
    """Give the orbital letter of the valence orbital of a Kurucz level name, or None."""
    letters = re.findall(r"[spdfgh]", label_valence_word(levelname))
    return letters[-1] if letters else None


def label_valence_n(levelname: str) -> int | None:
    """Give the n that a Kurucz level label writes for its valence orbital, or None (see get_level_valence_n())."""
    part = label_valence_word(levelname)
    if not part:
        return None

    if part[-1] not in "spdfghijklmnopqr":
        # the end of the string is a number of electrons in the orbital, not a principal quantum number: remove it
        if not part[-1].isdigit():
            return None
        part = part.rstrip(string.digits)

    # the digits before the valence orbital letter. A Kurucz label writes the electron count of
    # the shell before them without a space. "s25p" is 5s2 5p, "f36s" is 4f3 6s and "f125d" is
    # 4f12 5d. So a run of digits that follows an orbital letter starts with that count. The
    # extendedatoms labels write the first orbital with its n and no count: "5s14d" is 5s 14d.
    # A lower-case letter is an orbital letter here: the term letters are upper case.
    nmatch = re.search(r"(?:(\d)?([a-z]))?(\d+)([a-z])$", part)
    if nmatch is None:
        return None
    if nmatch.group(1) and nmatch.group(2) and len(nmatch.group(3)) <= 2:
        # n is at most two digits, so a three-digit run holds a count too ("3d104s" is 3d10 4s)
        return int(nmatch.group(3))
    return split_count_and_n(nmatch.group(2) or "", nmatch.group(3), nmatch.group(4))
