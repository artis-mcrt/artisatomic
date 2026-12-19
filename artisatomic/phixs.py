"""Downsample photoionisation cross section tables and estimate hydrogenic ones where none exist."""

import math
import typing as t
from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt
import polars as pl

from artisatomic import readhillierdata
from artisatomic.base import count_text
from artisatomic.base import elsymbols
from artisatomic.base import h_over_kb_in_K_sec
from artisatomic.base import hc_in_ev_angstrom
from artisatomic.base import hc_in_ev_cm
from artisatomic.base import log_and_print
from artisatomic.base import log_comment
from artisatomic.base import log_detail
from artisatomic.base import log_source
from artisatomic.base import output_xgrid
from artisatomic.base import parallel_map
from artisatomic.base import path_in_data_folder
from artisatomic.base import phixs_nu_cubed_tail
from artisatomic.base import PhixsChannels
from artisatomic.base import ryd_to_ev
from artisatomic.base import ryd_to_hz


def match_hydrogenic_phixs(
    atomic_number: int,
    energy_levels: pl.DataFrame,
    ionization_energy_ev: float,
    ion_handler: str,
    get_level_valence_n: Callable[[str], int | None] | None,
    args,
    flog,
) -> tuple[npt.NDArray[np.float64], list[list[tuple[int, float]]], npt.NDArray[np.float64]]:
    """Estimate photoionisation cross sections for a data set that supplies none.

    This applies to any handler, not to one source only. The function assigns a hydrogenic cross
    section to each of the -nlevels_hydrogenic_for_unknown_phixs lowest levels by energy. It
    scales the cross section to that level's own ionisation threshold, with the upper ion's ground
    state as the only target.

    That option defaults to 100, so the estimate is on unless the user sets it to 0. The option
    bounds the levels considered and not the tables produced. A level at or above the ionisation
    energy gets no table but still counts towards the limit. The function sorts the levels by
    energy here, because a reader can keep its file's order.

    The caller reaches this function only for an ion whose handler returned no cross sections at
    all. An estimate therefore never replaces or extends real data. The granularity is the whole
    ion. An ion whose handler covered even one level keeps exactly the levels that the handler
    covered. The other levels get no photoionisation and no hydrogenic estimate.

    get_level_valence_n is the handler's own level-name parser. The handler registry in
    iondata.py holds it. None means that the handler has no parser. The ion then gets no
    estimate, and this function writes a warning.

    The parser returns None for a name it cannot read. Such a level gets no estimate, and the
    log file records it. The hydrogenic tables cover n = 1 to max_hyd_gaunt_n only. A level
    outside that range also gets no estimate, and the function does not read past the table.
    """
    if get_level_valence_n is None:
        log_comment(
            flog,
            ("adata",),
            "WARNING: This ion has no photoionisation table. Its data source gives no cross section, and the"
            f" {ion_handler} handler has no parser for the principal quantum number that the hydrogenic estimate"
            " needs.",
        )
        return np.empty((0, args.nphixspoints)), [], np.empty(0)

    log_and_print(
        flog,
        f"artisatomic uses hydrogenic photoionisation cross sections for Z={atomic_number} {elsymbols[atomic_number]}",
    )
    # This loads the tables on the first call. The range test below reads max_hyd_gaunt_n, which
    # is -1 before the load, and the loop would then skip every level as out of range.
    readhillierdata.read_hyd_phixsdata()

    photoionization_crosssections = np.zeros((energy_levels.height, args.nphixspoints))
    photoionization_targetfractions: list[list[tuple[int, float]]] = [[] for _ in range(energy_levels.height)]
    photoionization_thresholds_ev = np.full(energy_levels.height, np.nan)
    phixstables = {}
    # The lowest levels by energy, whatever order the reader kept them in. The stable sort keeps
    # levels of one energy in id order, and the code indexes every array here by level id.
    lowest_levels = energy_levels.sort("energyabovegsinpercm", maintain_order=True).head(
        args.nlevels_hydrogenic_for_unknown_phixs
    )
    # the counts of the levels that get no table, for one summary line in the comment block
    levels_above_ionization = 0
    levels_without_n = 0
    levels_outside_tables = 0
    for level in lowest_levels.iter_rows(named=True):
        levelindex = level["levelid"]
        en_ev = hc_in_ev_cm * level["energyabovegsinpercm"]
        threshold_ev = ionization_energy_ev - en_ev
        if threshold_ev <= 0.0:
            # level lies above the ionisation energy, so there is nothing to ionise from
            levels_above_ionization += 1
            continue

        n = get_level_valence_n(level["levelname"])
        if n is None:
            log_and_print(
                flog,
                f"WARNING: level name '{level['levelname']}' has no principal quantum number, so the level"
                " gets no hydrogenic cross section",
            )
            levels_without_n += 1
            continue
        if n < 1 or n > readhillierdata.max_hyd_gaunt_n:
            log_and_print(
                flog,
                f"WARNING: n={n} of level '{level['levelname']}' is outside the hydrogenic tables"
                f" (1 to {readhillierdata.max_hyd_gaunt_n}), so the level gets no hydrogenic cross section",
            )
            levels_outside_tables += 1
            continue

        photoionization_thresholds_ev[levelindex] = threshold_ev
        lambda_angstrom = hc_in_ev_angstrom / threshold_ev
        # get_hydrogenic_n_phixstable() already scales by the effective charge, since its
        # scale factor 7.91 / (E_threshold / Ryd) / n is the Kramers result 7.91 * n / Z_eff^2
        # (Kramers 1923, Phil. Mag., 46, 836-871, doi:10.1080/14786442308565244)
        phixstables[levelindex] = readhillierdata.get_hydrogenic_n_phixstable(lambda_angstrom=lambda_angstrom, n=n)
        photoionization_targetfractions[levelindex] = [(0, 1.0)]  # the upper ion's ground state

    if not phixstables:
        log_comment(
            flog,
            ("adata",),
            "WARNING: This ion has no photoionisation table. Its data source gives no cross section, and the"
            f" hydrogenic estimate gives no table to the lowest {count_text(lowest_levels.height, 'level')}."
            f" {count_text(levels_above_ionization, 'level')} {'is' if levels_above_ionization == 1 else 'are'}"
            " at or above the ionisation energy."
            f" {count_text(levels_without_n, 'level name')} {'has' if levels_without_n == 1 else 'have'}"
            " no principal quantum number."
            f" {count_text(levels_outside_tables, 'level')} {'has' if levels_outside_tables == 1 else 'have'}"
            " a principal quantum number outside the hydrogenic tables.",
        )

    # ARTIS stops for an ion with a table for an excited level and none for the ground level
    # (input.cc). The ground level is the first of the levels in energy order.
    if phixstables and lowest_levels["levelid"][0] not in phixstables:
        log_comment(
            flog,
            ("adata",),
            "WARNING: the ground level gets no hydrogenic photoionisation table, so artisatomic gives no table to any"
            " level of this ion. ARTIS needs a table for the ground level if an excited level has one.",
        )
        return np.empty((0, args.nphixspoints)), [], np.empty(0)

    reduced_phixs_dict = reduce_phixs_tables(
        phixstables,
        args.optimaltemperature,
        args.nphixspoints,
        args.phixsnuincrement,
        label=f"Z={atomic_number} {elsymbols[atomic_number]} hydrogenic estimate",
        interpolation=args.phixsinterpolation,
    )
    for levelindex, reduced_phixs_table in reduced_phixs_dict.items():
        photoionization_crosssections[levelindex] = reduced_phixs_table

    # only an ion that got a table names the estimate as its source
    if reduced_phixs_dict:
        gauntpath = path_in_data_folder(readhillierdata.hyd_gaunt_filename(), readhillierdata.hillier_folder)
        log_source(
            flog,
            ("phixsdata",),
            "the cross sections",
            "the hydrogenic estimate of artisatomic. It is the cross section of Kramers, H. A. (1923),"
            " Phil. Mag., 46, 836-871, doi:10.1080/14786442308565244, with the Gaunt factors of CMFGEN in"
            f" {gauntpath}",
        )

        skipped = levels_above_ionization + levels_without_n + levels_outside_tables
        if skipped:
            log_comment(
                flog,
                ("phixsdata",),
                f"{skipped} of the lowest {lowest_levels.height} levels got no hydrogenic table:"
                f" {levels_above_ionization} are at or above the ionisation energy, {levels_without_n} have a level"
                f" name with no principal quantum number, and {levels_outside_tables} have an n outside the"
                " hydrogenic tables.",
            )

    return photoionization_crosssections, photoionization_targetfractions, photoionization_thresholds_ev


# Every multi-route target of the CMFGEN test sets is above 3%, so the value only acts on the QUB Co data.
PHIXS_TARGET_FRACTION_CUT = 0.02


class PhixsRoutes[TargetType](t.NamedTuple):
    """The one output table of a level and the targets of its routes, from combine_phixs_routes()."""

    table: npt.NDArray[np.float64]
    # the kept targets with their fractions, and the open targets with their factors
    fractions: list[tuple[TargetType, float]]
    factors: list[tuple[TargetType, float]]
    # the open targets that the cut removes
    dropped: list[tuple[TargetType, float]]


def combine_phixs_routes[TargetType](
    routes: list[tuple[TargetType, npt.NDArray[np.float64]]], fractioncut: float = PHIXS_TARGET_FRACTION_CUT
) -> PhixsRoutes[TargetType]:
    """Combine the routes of one level into one table and the fractions of its targets.

    Each route is a target and its reduced table. The output format carries one table for each
    level. ARTIS reads that table at the ratio of the frequency to the edge of each target, then
    applies the fraction of the target. The table is therefore the sum of the reduced tables.
    Each reduced table is on the ratio grid of its own route, which is the grid that ARTIS reads
    for that target. A target then gets its share of the total shape.

    The factor of a target is the sum of the cross sections in its reduced table. A zero factor
    means that the route is closed. The function keeps each target whose share of the total is
    greater than fractioncut. It also keeps every target with the largest positive factor.

    The sum is exact for routes of one shape. For routes of different shapes it spreads the
    error over the targets, so no target gets a zero where its own route is open. With no open
    route the table is zero and the fraction list is empty.
    """
    if not routes:
        msg = "combine_phixs_routes() needs at least one route"
        raise ValueError(msg)
    openroutes = [(target, reduced, float(reduced.sum())) for target, reduced in routes if reduced.any()]
    factors = [(target, factor) for target, _, factor in openroutes]
    if not openroutes:
        return PhixsRoutes(np.zeros_like(routes[0][1]), [], [], [])
    factor_sum = sum(factor for _, factor in factors)
    largest = max(factor for _, factor in factors)
    keptroutes = [
        (target, reduced, factor)
        for target, reduced, factor in openroutes
        if factor == largest or factor / factor_sum > fractioncut
    ]
    kepttargets = {target for target, _, _ in keptroutes}
    keptfactor_sum = sum(factor for _, _, factor in keptroutes)
    # a new array: the caller hands out the reduced tables, so this function must not mutate them
    return PhixsRoutes(
        np.sum([reduced for _, reduced, _ in keptroutes], axis=0),
        [(target, factor / keptfactor_sum) for target, _, factor in keptroutes],
        factors,
        [(target, factor) for target, factor in factors if target not in kepttargets],
    )


def recombination_point_weights(
    xgrid: npt.NDArray[np.float64],
    threshold_ryd: float,
    optimaltemperature: float,
    interpolation: t.Literal["linear", "classic"],
) -> npt.NDArray[np.float64]:
    """Give the weight of each output point in the recombination integral of ARTIS for one threshold.

    The integral is that of x^2 exp(-h nu_threshold (x - 1) / k T) times the cross section function
    that ARTIS builds from the points, with x = nu / nu_threshold. It goes from the threshold to the
    last point. The weights times a reduced table give the integral of the data source, because
    reduce_phixs_tables_worker() makes each value an average with the same weight.

    In linear mode, the weight of a point is the integral of its basis function. In classic mode,
    it is the integral from the point to the next point, and the last point has no weight.
    xgrid is the grid of output_xgrid(), which holds one point more than the output.
    """
    points = xgrid[:-1]
    a = h_over_kb_in_K_sec * ryd_to_hz / optimaltemperature * threshold_ryd
    start = points[:-1]
    width = np.diff(points)
    moment0, moment1, _ = weight_moments(start, width, a) * np.exp(-a * (start - 1.0))
    weights = np.zeros(len(points))
    if interpolation == "classic":
        weights[:-1] = moment0
    else:
        weights[:-1] = moment0 - moment1 / width
        weights[1:] += moment1 / width
    return weights


class PhixsRoutesByRate[TargetType](t.NamedTuple):
    """The one output table of a level and its targets, from combine_phixs_routes_by_rate()."""

    table: npt.NDArray[np.float64]
    # the kept targets with their fractions
    fractions: list[tuple[TargetType, float]]
    # each open target that the cut removes, with the fraction that it had when the cut removed it
    dropped: list[tuple[TargetType, float]]


def combine_phixs_routes_by_rate[TargetType](
    routes: list[tuple[TargetType, npt.NDArray[np.float64], float]],
    optimaltemperature: float,
    phixsnuincrement: float,
    interpolation: t.Literal["linear", "classic"],
    fractioncut: float = PHIXS_TARGET_FRACTION_CUT,
) -> PhixsRoutesByRate[TargetType]:
    """Combine the routes of one level into one table, so that each target keeps its recombination rate.

    combine_phixs_routes() takes the fractions from the plain sums of the reduced tables. That
    rule gives a target a wrong rate where the routes have different shapes. This rule keeps
    the rate of each target near its threshold, and the error goes to the frequencies far above it.

    Each route is a target, its reduced table, and its threshold in Rydberg. The output format
    carries one table for each level. ARTIS reads that table at the ratio of the frequency to the
    threshold of each target, then applies the fraction of the target. Each reduced table is on
    the ratio grid of its own route, which is the grid that ARTIS reads for that target.

    The table has the shape of the sum of the reduced tables. The fraction of a target times the
    table has the recombination integral of the reduced table of that target, at
    optimaltemperature (see recombination_point_weights()). One scale factor of the table makes
    the fractions sum to 1. Each target thus keeps its recombination rate, and the shape of its
    cross section changes. For one route, the result is the reduced table and the fraction 1.

    A route with a table of zeros is closed. The cut removes each target whose fraction is
    fractioncut or less, but never a target with the largest fraction. The function then makes the
    table and the fractions again from the routes that stay. It repeats the cut until each target
    that stays has a fraction above fractioncut. A fraction does not depend on the unit of the
    weight, but it depends on the threshold of its route.

    An open route has a recombination integral of zero if it has a cross section only at points
    with a weight of zero. Such a target gets the fraction 0, and the cut removes it. If each open
    route has an integral of zero, the plain sums of the reduced tables take the place of the
    integrals.

    With no open route the table is zero and the fraction list is empty.
    """
    if not routes:
        msg = "combine_phixs_routes_by_rate() needs at least one route"
        raise ValueError(msg)
    openroutes = [(target, reduced, threshold_ryd) for target, reduced, threshold_ryd in routes if reduced.any()]
    if not openroutes:
        return PhixsRoutesByRate(np.zeros_like(routes[0][1]), [], [])
    xgrid = output_xgrid(len(routes[0][1]), phixsnuincrement)
    weights = [
        recombination_point_weights(xgrid, threshold_ryd, optimaltemperature, interpolation)
        for _, _, threshold_ryd in openroutes
    ]
    integrals = [float(weight @ reduced) for weight, (_, reduced, _) in zip(weights, openroutes, strict=True)]
    if not any(integrals):
        weights = [np.ones_like(reduced) for _, reduced, _ in openroutes]
        integrals = [float(reduced.sum()) for _, reduced, _ in openroutes]

    kept = list(range(len(openroutes)))
    dropped: dict[int, float] = {}
    while True:
        # a new array: the caller hands out the reduced tables, so this function must not mutate them
        shape = np.sum([openroutes[index][1] for index in kept], axis=0)
        if len(kept) == 1:
            # The two dot products of one route can differ in the last bit, so no division here.
            table, fractions = shape, [1.0]
            break
        # a positive integral of a route gives a positive integral of the sum
        fractions = [
            integrals[index] / float(weights[index] @ shape) if integrals[index] > 0.0 else 0.0 for index in kept
        ]
        scale = sum(fractions)
        fractions = [fraction / scale for fraction in fractions]
        largest = max(fractions)
        below = {
            index: fraction
            for index, fraction in zip(kept, fractions, strict=True)
            if fraction != largest and fraction <= fractioncut
        }
        if not below:
            table = shape * scale
            break
        dropped |= below
        kept = [index for index in kept if index not in below]
    return PhixsRoutesByRate(
        table,
        [(openroutes[index][0], fraction) for index, fraction in zip(kept, fractions, strict=True)],
        [(openroutes[index][0], fraction) for index, fraction in sorted(dropped.items())],
    )


def level_quantum_numbers(dflevels: pl.DataFrame) -> list[tuple[int | None, int | None, int, int] | None]:
    """Give (2S + 1, L, 2J, parity) of each level, or None for a level with no known J or parity.

    A level with a known J and parity, but with no known term, gets None for 2S + 1 and L. The
    first rule of match_channels_to_levels() needs no term, so it can match such a level.

    An ADAS level frame has the columns twosplusone, l, j and parity. For each other frame, the
    function reads the term from the level name with the CMFGEN conventions. The function
    get_photoiontargetfractions() reads the target names with the same conventions. J comes from
    the column j. The parity comes from the column parity where it has a value, and from the level
    name if not. The jj-coupled names of the JPLT levels give no parity for an odd level.
    """
    names = dflevels["levelname"].to_list()
    nlevels = len(names)

    def column_values(name: str) -> list[t.Any]:
        return dflevels[name].to_list() if name in dflevels.columns else [None] * nlevels

    if "twosplusone" in dflevels.columns and "l" in dflevels.columns:
        terms = list(zip(column_values("twosplusone"), column_values("l"), [None] * nlevels, strict=True))
    else:
        terms = [readhillierdata.get_term_as_tuple(name) for name in names]
    quantumnumbers: list[tuple[int | None, int | None, int, int] | None] = []
    for (twosplusone, l, nameparity), j, columnparity in zip(
        terms, column_values("j"), column_values("parity"), strict=True
    ):
        parity = nameparity if columnparity is None else columnparity
        if j is None or parity is None or parity < 0:
            quantumnumbers.append(None)
        elif twosplusone is None or l is None or min(twosplusone, l) < 0:
            quantumnumbers.append((None, None, round(2 * j), int(parity)))
        else:
            quantumnumbers.append((int(twosplusone), int(l), round(2 * j), int(parity)))
    return quantumnumbers


# A target channel and a level of one calculation have the same energy. The threshold of a target
# channel is the first row of the file with a cross section above zero. The rows of the QUB files
# are 1e-5 Ryd (1.1 cm^-1) apart.
channel_energy_tolerance_percm = 10.0
# A target channel and a level of two data sets can differ by the error of a calculated energy.
channel_term_energy_tolerance_percm = 3000.0


def channel_excitation_energies(channels: PhixsChannels) -> dict[int, float]:
    """Give the energy of each target channel above the lowest channel, in cm^-1.

    The thresholds of the channels of one lower level differ by the energies of the targets. The
    function starts with the lower level that has the most channels, and the first such level if
    two have the same count. A different lower level can have a channel that this level does not
    have. Such a channel gets its energy from a channel that the two levels share. A channel with
    no such link has no entry.
    """
    ryd_to_percm = ryd_to_ev / hc_in_ev_cm
    remaining = sorted(
        (thresholds for thresholds in channels.thresholds_ryd.values() if thresholds), key=len, reverse=True
    )
    if not remaining:
        return {}
    energies = {channel: threshold * ryd_to_percm for channel, threshold in remaining.pop(0).items()}
    linked = True
    while remaining and linked:
        linked = False
        for thresholds in list(remaining):
            anchor = min((channel for channel in thresholds if channel in energies), default=None)
            if anchor is None:
                continue
            remaining.remove(thresholds)
            linked = True
            offset = energies[anchor] - thresholds[anchor] * ryd_to_percm
            for channel, threshold in thresholds.items():
                energies.setdefault(channel, threshold * ryd_to_percm + offset)
    lowest = min(energies.values())
    return {channel: energy - lowest for channel, energy in energies.items()}


class ChannelMatch(t.NamedTuple):
    """The level of the upper ion that a target channel goes to."""

    levelid: int
    energydifference_percm: float  # the energy of the level minus the energy of the target channel
    byenergy: bool  # True for the first rule of match_channels_to_levels(), and False for the second rule
    # False if 2S + 1 or L of the level is not that of the target channel. None if the level has no known term.
    sameterm: bool | None


def match_in_energy_order(
    channelenergies: list[float], levelenergies: list[float], tolerance: float
) -> list[int | None]:
    """Match two lists of energies in ascending order, and give the position of the level of each channel.

    A channel and its level differ by tolerance at most. The match keeps the energy order: a
    channel above another channel gets a level above the level of that channel. Of the matches of
    that kind, the function takes one with the largest count of channels. Of those, it takes the
    one with the smallest sum of the differences. A match of each channel to its nearest free
    level can leave a channel with no level where a complete match exists.
    """
    nchannels, nlevels = len(channelenergies), len(levelenergies)
    # best[i][j] is (count, -sum of the differences) for the first i channels and the first j levels
    best = [[(0, 0.0)] * (nlevels + 1) for _ in range(nchannels + 1)]
    for i in range(1, nchannels + 1):
        for j in range(1, nlevels + 1):
            options = [best[i - 1][j], best[i][j - 1]]
            difference = abs(channelenergies[i - 1] - levelenergies[j - 1])
            if difference <= tolerance:
                count, cost = best[i - 1][j - 1]
                options.append((count + 1, cost - difference))
            best[i][j] = max(options)
    matches: list[int | None] = [None] * nchannels
    i, j = nchannels, nlevels
    while i > 0 and j > 0:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            matches[i - 1] = j - 1
            i -= 1
            j -= 1
    return matches


def match_channels_to_levels(channels: PhixsChannels, dfupperlevels: pl.DataFrame) -> dict[int, ChannelMatch]:
    """Give the level of the upper ion for each target channel that has one.

    A level must have the J and the parity of the target channel. Each level gets one target
    channel. A target channel with no such level has no entry.

    The first rule takes the level at the energy of the target channel, within
    channel_energy_tolerance_percm. That rule applies to an upper ion from the same calculation.
    It does not need the term. For example, photo_input gives L = 2 for the target 29 of Co III,
    and the level at its energy is a 4P level.

    The second rule applies to the target channels and the levels that the first rule left. It
    matches the target channels of one term, J and parity to the levels with the same term, J and
    parity. The match keeps the energy order, within channel_term_energy_tolerance_percm (see
    match_in_energy_order()). That rule applies to an upper ion from another data set.
    """
    excitation = channel_excitation_energies(channels)
    levelenergies = dfupperlevels["energyabovegsinpercm"].to_list()
    levelnumbers = level_quantum_numbers(dfupperlevels)
    matches: dict[int, ChannelMatch] = {}
    used: set[int] = set()
    for channel, energy in sorted(excitation.items()):
        twosplusone, l, twoj, parity = channels.quantumnumbers[channel]
        # a level id occurs one time, so the comparison of two candidates never reaches the numbers
        candidates = [
            (abs(levelenergies[levelid] - energy), levelid, numbers)
            for levelid, numbers in enumerate(levelnumbers)
            if numbers is not None and levelid not in used and numbers[2:] == (twoj, parity)
        ]
        best = min(candidates, default=None)
        if best is not None and best[0] <= channel_energy_tolerance_percm:
            _, levelid, numbers = best
            sameterm = None if numbers[0] is None else numbers[:2] == (twosplusone, l)
            matches[channel] = ChannelMatch(levelid, levelenergies[levelid] - energy, byenergy=True, sameterm=sameterm)
            used.add(levelid)

    for numbers in sorted({channels.quantumnumbers[channel] for channel in excitation if channel not in matches}):
        termchannels = sorted(
            (energy, channel)
            for channel, energy in excitation.items()
            if channel not in matches and channels.quantumnumbers[channel] == numbers
        )
        termlevels = sorted(
            (levelenergies[levelid], levelid)
            for levelid, levelnumber in enumerate(levelnumbers)
            if levelnumber == numbers and levelid not in used
        )
        positions = match_in_energy_order(
            [energy for energy, _ in termchannels],
            [energy for energy, _ in termlevels],
            channel_term_energy_tolerance_percm,
        )
        for (energy, channel), position in zip(termchannels, positions, strict=True):
            if position is not None:
                levelenergy, levelid = termlevels[position]
                matches[channel] = ChannelMatch(levelid, levelenergy - energy, byenergy=False, sameterm=True)
                used.add(levelid)
    return matches


def resolve_phixs_channels(
    channels: PhixsChannels,
    dfupperlevels: pl.DataFrame,
    crosssections: npt.NDArray[np.float64],
    targetfractions: list[list[tuple[int, float]]],
    flog,
) -> None:
    """Fill the cross sections and the target fractions of an ion from its target channels.

    The function first selects the target channels: each one that match_channels_to_levels() gives
    a level of the upper ion. A target channel with no such level has no target in the output. Its
    cross section goes away, and the comment block reports the share.

    The target channels of a level have different shapes, so combine_phixs_routes_by_rate() then
    gives the table and the fractions of each level. It applies the cut of the weak targets to the
    selected target channels. The two steps are separate, so the cut sees each target channel that
    has a target. The file comment describes the rule of the plain sums, so the comment block of
    the ion states the rule of this function.

    The threshold of a route is the threshold of its target channel in the source, as in the
    downsample. ARTIS takes the threshold of a target from the level energies, which can be
    different.

    The function stops the run if the source has cross sections, but no level gets a table. The
    ion then has no comment block, so no output file would show the loss.
    """
    matches = match_channels_to_levels(channels, dfupperlevels)
    uppernames = dfupperlevels["levelname"].to_list()
    nchannels = len(channels.quantumnumbers)
    # a target channel that has no cross section for any lower level loses nothing
    withdata = sorted({channel for reducedtables in channels.reducedtables.values() for channel in reducedtables})
    unmatched = [channel for channel in withdata if channel not in matches]
    log_comment(
        flog,
        ("phixsdata",),
        f"{len(matches):d} of the {nchannels:d} target channels {'matches' if len(matches) == 1 else 'match'} a level"
        " of the upper ion. A match needs the J and the parity of the level, and the energy or the term of the level.",
    )
    log_comment(
        flog,
        ("phixsdata",),
        "The targets of this ion have a different rule from the file comment. A level has one table, with the"
        " shape of the sum of the reduced tables of its targets. The fraction of a target times that table keeps the"
        " recombination rate from the target, at the temperature T of the file comment. The target cut removes a"
        " target by its fraction, and not by the sum of its reduced table.",
    )
    for channel, match in sorted(matches.items()):
        twosplusone, l, _, _ = channels.quantumnumbers[channel]
        uppertext = f"the upper level {match.levelid + 1}, {uppernames[match.levelid]}"
        offsettext = f"The level is {match.energydifference_percm:+.1f} cm^-1 from the target channel."
        if not match.byenergy:
            log_detail(
                flog,
                ("phixsdata",),
                "target channel matched by the term",
                f"The target channel {channel + 1} goes to {uppertext}, which has the term, J and parity of the target"
                f" channel. {offsettext}",
            )
        elif match.sameterm is None:
            log_detail(
                flog,
                ("phixsdata",),
                "target channel to a level with no term",
                f"The target channel {channel + 1} goes to {uppertext}, at its energy and with its J and parity. The"
                " name of that level gives no term.",
            )
        elif not match.sameterm:
            log_detail(
                flog,
                ("phixsdata",),
                "target channel with a different term",
                f"The source gives 2S + 1 = {twosplusone} and L = {l} for the target channel {channel + 1}. The level"
                f" at its energy, with its J and its parity, is {uppertext}. The run takes that level as the target.",
            )
        else:
            # The output gives the target level of this match, and the offset is in the tolerance. So the
            # line has no information for a user of the output files.
            log_and_print(flog, f"The target channel {channel + 1} goes to {uppertext}. {offsettext}")
    if unmatched:
        log_comment(
            flog,
            ("phixsdata",),
            f"WARNING: The upper ion has no level for {count_text(len(unmatched), 'target channel')} with a cross"
            " section. The output does not have the cross section of each such target channel.",
        )
    for channel in unmatched:
        twosplusone, l, twoj, parity = channels.quantumnumbers[channel]
        log_detail(
            flog,
            ("phixsdata",),
            "target channel with no level",
            f"The target channel {channel + 1} has no level of the upper ion. It has 2S + 1 = {twosplusone},"
            f" L = {l}, 2J = {twoj} and the parity {parity}.",
        )
    nlevelswithdata = 0
    nlevelswithtable = 0
    for lowerlevelid, reducedtables in sorted(channels.reducedtables.items()):
        total = sum(float(reduced.sum()) for reduced in reducedtables.values())
        routes = [
            (matches[channel].levelid, reduced, channels.thresholds_ryd[lowerlevelid][channel])
            for channel, reduced in reducedtables.items()
            if channel in matches
        ]
        # the reduced tables are not negative, so a zero sum means that each route is closed
        matchedtotal = sum(float(reduced.sum()) for _, reduced, _ in routes)
        if total > 0.0:
            nlevelswithdata += 1
        if matchedtotal == 0.0:
            # the code assigns nothing for this level, so write_phixs_data() will skip it
            if total > 0.0:
                log_detail(
                    flog,
                    ("phixsdata",),
                    "level with cross sections only to target channels with no level",
                    f"WARNING: No target channel of level {lowerlevelid + 1} with a cross section has a level of the"
                    " upper ion, so the level gets no table.",
                )
            else:
                log_detail(
                    flog,
                    ("phixsdata",),
                    "level with zero cross section to each target",
                    f"WARNING: level {lowerlevelid + 1} has a zero cross section to each target, so it gets no table.",
                )
            continue
        combined = combine_phixs_routes_by_rate(
            routes, channels.optimaltemperature, channels.phixsnuincrement, channels.interpolation
        )
        if matchedtotal < total:
            log_detail(
                flog,
                ("phixsdata",),
                "cross section of the target channels with no level",
                f"The target channels with no level of the upper ion hold {1.0 - matchedtotal / total:.2%} of the"
                f" reduced cross section of level {lowerlevelid + 1}.",
            )
        for target, fraction in combined.dropped:
            log_detail(
                flog,
                ("phixsdata",),
                "target removed by the cut",
                f"The output drops the upper level {target + 1} as a target of level {lowerlevelid + 1}. Its fraction"
                f" before the cut is {fraction:.2%}, which is at most {PHIXS_TARGET_FRACTION_CUT:.0%}. Another target"
                " has a larger fraction.",
            )
        kepttargets = {target for target, _ in combined.fractions}
        keptfactor = sum(float(reduced.sum()) for target, reduced, _ in routes if target in kepttargets)
        log_detail(
            flog,
            ("phixsdata",),
            "targets after the cut",
            f"Level {lowerlevelid + 1} keeps {len(combined.fractions):d} of {count_text(len(routes), 'target')}, with"
            f" {keptfactor / matchedtotal:.2%} of the reduced cross section of its matched target channels.",
        )
        targetfractions[lowerlevelid] = combined.fractions
        crosssections[lowerlevelid] = combined.table
        nlevelswithtable += 1
    if nlevelswithdata > 0 and nlevelswithtable == 0:
        msg = (
            "No target channel with a cross section matches a level of the upper ion. Thus no level of the lower ion"
            " gets a cross section table. Select a handler for the upper ion that gives the J and the parity of each"
            " level."
        )
        raise ValueError(msg)


def reduce_phixs_tables[KeyType](
    dicttables: dict[KeyType, npt.NDArray[np.float64]],
    optimaltemperature: float,
    nphixspoints: int,
    phixsnuincrement: float,
    label: str | None = None,
    interpolation: t.Literal["linear", "classic"] = "linear",
) -> dict[KeyType, npt.NDArray[np.float64]]:
    """Downsample each 2D table of (energy, cross section) points into a 1D array.

    The energies must be in Rydberg. The function reads the first (lowest) energy point as the
    threshold energy.

    The result keeps the key type: callers index the tables by level name or by level id.

    label names the source of the tables, for example "Z=27 Co II phot_data_A". A key alone does
    not say which ion or which file the table came from. The messages of the worker name both.
    """
    print(f"Processing {len(dicttables.keys()):d} phixs tables")

    # One call reduces many tables onto one grid. The worker gets that grid and builds none.
    xgrid = output_xgrid(nphixspoints, phixsnuincrement)

    return dict(
        zip(
            dicttables.keys(),
            parallel_map(
                partial(
                    reduce_phixs_tables_worker, optimaltemperature, xgrid, label=label, interpolation=interpolation
                ),
                dicttables.values(),
                dicttables.keys(),
            ),
            strict=True,
        )
    )


gauss_legendre_5 = tuple(zip(*np.polynomial.legendre.leggauss(5), strict=True))


def weight_moments(start: npt.NDArray[np.float64], width: npt.NDArray[np.float64], a: float) -> npt.NDArray[np.float64]:
    """Integrate E^2 exp(-a s) s^k over each segment, for k = 0, 1 and 2.

    E = start + s is the energy, and s goes from 0 to the width of the segment. The result has one
    row for each k.

    A segment narrower than 0.25 kT takes a Gauss-Legendre rule of five points, with an error below
    1e-12. A wider segment takes the exact integral. Each rule fails where the other works. Five
    points miss the weight at the low end of a segment that is many kT wide. The exact form loses
    digits in a narrow segment.
    """
    moments = np.zeros((3, len(width)))
    for node, nodeweight in gauss_legendre_5:
        offset = 0.5 * (node + 1.0) * width
        weight = 0.5 * nodeweight * width * (start + offset) ** 2 * np.exp(-a * offset)
        moments[0] += weight
        weight *= offset
        moments[1] += weight
        moments[2] += weight * offset

    wide = a * width > 0.25
    # a very high temperature has no wide segment, and a power of its a underflows to zero
    if not wide.any():
        return moments
    # exponential[k] is the integral of s^k exp(-a s): k! / a^(k+1) (1 - exp(-t) (1 + t + ... + t^k / k!)),
    # with t = a * width
    twidth = a * width[wide]
    exp_minus_t = np.exp(-twidth)
    exponential = []
    partialsum = np.zeros_like(twidth)
    term = np.ones_like(twidth)
    for k in range(5):
        if k > 0:
            term = term * twidth / k
        partialsum += term
        exponential.append(math.factorial(k) / a ** (k + 1) * (1.0 - exp_minus_t * partialsum))
    # E^2 = start^2 + 2 start s + s^2
    for k in range(3):
        moments[k, wide] = (
            start[wide] ** 2 * exponential[k] + 2.0 * start[wide] * exponential[k + 1] + exponential[k + 2]
        )
    return moments


def reduce_phixs_tables_worker(
    optimaltemperature: float,
    xgrid: npt.NDArray[np.float64],
    tablein: np.ndarray,
    key: object = None,
    label: str | None = None,
    interpolation: t.Literal["linear", "classic"] = "linear",
) -> np.ndarray:
    """Downsample one cross section table onto the output's nu/nu_edge grid.

    ARTIS builds a cross section function from the output points. The output values make the
    integral of that function equal to the integral of the input, with the weight
    nu^2 exp(-h nu / k T). That weight preserves the recombination rate at optimaltemperature, and
    not the cross section itself.

    In linear mode, ARTIS joins the points with straight lines, and its recombination integral ends
    at the last point. Each value is the average of the input with the weight times the basis
    function of its point. That function is 1 at the point and falls linearly to 0 at each
    neighbour point. The basis functions sum to 1, so the averages preserve the integral.

    In classic mode, ARTIS holds each value constant from its point to the next point. Each value
    is the average of the input over that interval. The recombination integral of ARTIS ends at the
    last point also. The last value is the average over one step above the last point. ARTIS takes
    no cross section above the last point, so it does not use that value.

    Each exponential has the low end of its interval or of its basis function as the reference
    energy. A constant factor cancels in an average, and the absolute weight underflows to zero for
    h nu / k T > 745. That is every point above about 64 eV at -optimaltemperature 1000.

    xgrid is the nu/nu_edge grid of the output, which reduce_phixs_tables() builds once for the
    whole batch. It holds one point more than the output, to close the last interval of classic mode.

    key is the key of the table in the dict that reduce_phixs_tables() received, for example a
    level name. label names the source of the batch. The messages below name both.
    parallel_map() maps a batch of tables, so the caller cannot catch an error for one table and
    add the key itself.
    """
    labeltext = "" if label is None else f" The tables come from {label}."
    keytext = "" if key is None else f" The key of the table is {key!r}."
    npoints = len(xgrid) - 1

    if len(tablein) == 0:
        return np.zeros(npoints)

    threshold = tablein[0][0]
    # tablein is an array of pairs (energy, phixs cross section). Split it once, because numpy
    # re-slices a strided view of a 2D array every time.
    energies = np.ascontiguousarray(tablein[:, 0])
    sigmas = np.ascontiguousarray(tablein[:, 1])
    invalid = np.flatnonzero(~np.isfinite(sigmas) | (sigmas < 0.0))
    if invalid.size:
        row = int(invalid[0])
        msg = f"A source cross section is not finite and non-negative at row {row + 1}: {sigmas[row]}.{labeltext}{keytext}"
        raise ValueError(msg)
    invalid = np.flatnonzero(~np.isfinite(energies))
    if invalid.size:
        row = int(invalid[0])
        msg = f"A source energy is not finite at row {row + 1}: {energies[row]}.{labeltext}{keytext}"
        raise ValueError(msg)
    # A zero threshold means that the level has no cross section.
    if threshold == 0.0:
        return np.zeros(npoints)
    # not an assert: np.searchsorted() and np.interp() below both give a wrong result for a
    # table that decreases in energy. This function also reads the first energy as the threshold.
    if np.any(np.diff(energies) < 0.0):
        msg = (
            f"The energy column of a photoionisation table decreases. The table shape is {tablein.shape}"
            f" and the first energy is {threshold:.6e} Ryd.{labeltext}{keytext}"
        )
        raise ValueError(msg)

    # the ends of the intervals between the points, in Rydberg
    edges = (xgrid if interpolation == "classic" else xgrid[:-1]) * threshold
    if energies[-1] < edges[-1]:
        # The nu^-3 tail above the table is not linear. It gets 50 points for each step of the output.
        ntail = math.ceil(50 * (edges[-1] - energies[-1]) / (edges[1] - edges[0]))
        tail = np.linspace(energies[-1], edges[-1], num=ntail + 1)[1:]
        sigmas = np.append(sigmas, phixs_nu_cubed_tail(sigmas[-1], energies[-1], tail))
        energies = np.append(energies, tail)

    # The grid holds each table sample and each edge. The cross section is then linear on each
    # segment between two grid points, and each segment belongs to one interval. A table can give
    # two cross sections at one energy (a step). The samples keep their order, and an edge at the
    # energy of a sample would split the step.
    newedges = edges[~np.isin(edges, energies)]
    grid = np.concatenate((energies, newedges))
    sigma = np.concatenate((sigmas, np.interp(newedges, energies, sigmas)))
    order = np.argsort(grid, kind="stable")
    order = order[: np.searchsorted(grid[order], edges[-1], side="right")]
    grid = grid[order]
    sigma = sigma[order]

    start = grid[:-1]
    width = np.diff(grid)
    slope = np.divide(np.diff(sigma), width, out=np.zeros_like(width), where=width > 0.0)
    # a step at the last edge gives a segment of zero width that starts there
    interval = np.minimum(np.searchsorted(edges, start, side="right") - 1, len(edges) - 2)
    low = edges[interval]
    high = edges[interval + 1]
    a = h_over_kb_in_K_sec * ryd_to_hz / optimaltemperature

    def point_integrals(moment0: npt.NDArray[np.float64], moment1: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Add the segment integrals of each point. moment1 has the extra factor s of its segment."""
        if interpolation == "classic":
            return np.bincount(interval, weights=moment0, minlength=npoints)
        # the basis function of the low point is (high - E) / (high - low), and E = start + s
        to_low_point = ((high - start) * moment0 - moment1) / (high - low)
        to_high_point = ((start - low) * moment0 + moment1) / (high - low)
        # the reference energy of a point is the point below it, which is one interval below `low`
        step_factor = np.append(1.0, np.exp(-a * np.diff(edges)))
        return step_factor * np.bincount(interval, weights=to_low_point, minlength=npoints) + np.bincount(
            interval + 1, weights=to_high_point, minlength=npoints
        )

    # Large grid steps can overflow the weights even when every source value is finite. An average
    # is then NaN or infinite, and the check below stops the run, so numpy gives no warning here.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        weight0, weight1, weight2 = weight_moments(start, width, a) * np.exp(-a * (start - low))
        integralnosigma = point_integrals(weight0, weight1)
        # the cross section on a segment is sigma[:-1] + slope * s
        integralwithsigma = point_integrals(
            sigma[:-1] * weight0 + slope * weight1, sigma[:-1] * weight1 + slope * weight2
        )
        averages = integralwithsigma / integralnosigma
    if not (np.all(integralnosigma > 0.0) and np.all(np.isfinite(averages)) and np.all(averages >= 0.0)):
        msg = (
            f"A photoionisation bin average is not a finite number of 0 or more. The table shape is"
            f" {tablein.shape}, the threshold energy is {threshold:.6e} Ryd, the smallest weighted"
            f" integral is {integralwithsigma.min():.6e} and the smallest weight integral is"
            f" {integralnosigma.min():.6e}. Check the cross sections, -phixsnuincrement and"
            f" -optimaltemperature.{labeltext}{keytext}"
        )
        raise ValueError(msg)
    return averages
