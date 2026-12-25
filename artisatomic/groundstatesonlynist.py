"""Read ground states only, from the NIST ground-state table.

The table is an export of the NIST Atomic Spectra Database: Kramida, A., Ralchenko, Yu., Reader, J.
and NIST ASD Team, https://physics.nist.gov/asd, doi:10.18434/T4W30F.
"""

import typing as t
from functools import cache

import polars as pl

from artisatomic.base import add_handlers_if_not_set
from artisatomic.base import EnergyLevel
from artisatomic.base import log_and_print
from artisatomic.base import log_comment
from artisatomic.base import path_in_data_folder
from artisatomic.base import PYDIR

datafilepath = PYDIR / ".." / "atomic-data-groundstatesonlynist" / "groundstates.dat"

description = (
    "ground states only, from the NIST Atomic Spectra Database. Kramida, A., Ralchenko, Yu., Reader, J. and NIST ASD"
    " Team, https://physics.nist.gov/asd, doi:10.18434/T4W30F"
)


@cache
def read_groundstates_table() -> pl.DataFrame:
    """Read the whole NIST ground-state table once. Every ion reads its row from this frame."""
    return pl.read_csv(datafilepath, separator="\t")


def read_ground_levels(atomic_number, ion_stage, flog):
    """Read the ground state of one ion from the NIST ground-state table."""
    # the transitiondata.txt block needs its source file also, although this handler gives no transition
    log_comment(
        flog,
        ("adata", "transitiondata"),
        f"The ground level and the ionisation energy come from {path_in_data_folder(datafilepath, datafilepath.parent)}.",
    )
    groundstatesdata = read_groundstates_table()

    this_ion = groundstatesdata.filter(
        (pl.col("Z") == atomic_number) & (pl.col("ion") == ion_stage),
    )

    if this_ion.is_empty():
        msg = f"groundstates.dat has no row for Z={atomic_number} ion_stage {ion_stage}"
        raise ValueError(msg)
    ionization_energy_in_ev = this_ion["IonizationEnergy"].item(0)
    log_and_print(flog, f"The table gives an ionisation energy of {ionization_energy_in_ev} eV.")
    energy_levels = [
        EnergyLevel(
            levelname=this_ion["config"].item(0),
            parity=0,
            g=this_ion["g"].item(0),
            energyabovegsinpercm=0.0,
        ),
    ]
    transitions: list[t.Any] = []

    return ionization_energy_in_ev, energy_levels, transitions


def extend_ion_list(ion_handlers):
    """Add every ion in the NIST ground-state table to ion_handlers under the "gsnist" handler."""
    groundstatesdata = read_groundstates_table()

    return add_handlers_if_not_set(ion_handlers, groundstatesdata.select("Z", "ion").iter_rows(), "gsnist")
