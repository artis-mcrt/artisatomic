#!/usr/bin/env python3
"""Tests for the artisatomic readers, parsers and output writers."""

import argparse
import contextlib
import functools
import hashlib
import importlib
import io
import itertools
import json
import operator
import pickle  # ruff: ignore[suspicious-pickle-import]  # the test writes a pandas HDFStore
import re
import sys
import typing as t
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from xopen import xopen

from artisatomic import hdf5_to_parquet
from artisatomic import readadasdata
from artisatomic import readfacdata
from artisatomic import readfloers25data
from artisatomic import readhillierdata
from artisatomic import readhillierdata as rhd
from artisatomic import readkuruczdata
from artisatomic import readmonsdata
from artisatomic import readtanakajpltdata
from artisatomic.base import add_handlers_if_not_set
from artisatomic.base import converted_parquet_path
from artisatomic.base import drop_transitions_of_levels
from artisatomic.base import empty_transitions_schema
from artisatomic.base import find_file_check_extension
from artisatomic.base import find_file_check_extension_or_raise
from artisatomic.base import fortran_float
from artisatomic.base import gf_to_a_coefficient
from artisatomic.base import h_in_ev_seconds
from artisatomic.base import h_over_kb_in_K_sec
from artisatomic.base import hc_in_ev_angstrom
from artisatomic.base import hc_in_ev_cm
from artisatomic.base import IonLog
from artisatomic.base import leveltuples_to_pldataframe
from artisatomic.base import output_xgrid
from artisatomic.base import PhixsChannels
from artisatomic.base import PhixsData
from artisatomic.base import PYDIR
from artisatomic.base import resolve_transition_levelid_columns
from artisatomic.base import rewrite_file_as_utf8
from artisatomic.base import ryd_to_ev
from artisatomic.base import ryd_to_hz
from artisatomic.base import scan_file_lines
from artisatomic.base import transition_count_of_level
from artisatomic.base import upsilon_frame
from artisatomic.base import upsilon_schema
from artisatomic.base import xopen_check_extension
from artisatomic.cli import build_parser
from artisatomic.levelnames import convert_eissner_to_standard
from artisatomic.levelnames import expand_standard_config
from artisatomic.levelnames import get_config_parity
from artisatomic.levelnames import has_merged_orbital
from artisatomic.levelnames import interpret_configuration
from artisatomic.levelnames import is_eissner_config
from artisatomic.output import add_level_ids_forbidden
from artisatomic.output import write_adata
from artisatomic.output import write_phixs_data
from artisatomic.output import write_transition_data
from artisatomic.phixs import combine_phixs_routes
from artisatomic.phixs import combine_phixs_routes_by_rate
from artisatomic.phixs import level_quantum_numbers
from artisatomic.phixs import match_channels_to_levels
from artisatomic.phixs import match_hydrogenic_phixs
from artisatomic.phixs import PHIXS_TARGET_FRACTION_CUT
from artisatomic.phixs import recombination_point_weights
from artisatomic.phixs import reduce_phixs_tables_worker
from artisatomic.phixs import resolve_phixs_channels


def phixs_args(**overrides: t.Any) -> argparse.Namespace:
    """Build the command-line options with their defaults, so the tests run the values the command runs."""
    args = build_parser().parse_args([])
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def make_phixs_channels(
    quantumnumbers: list[tuple[int, int, int, int]],
    reducedtables: dict[int, dict[int, np.ndarray]],
    thresholds_ryd: dict[int, dict[int, float]],
) -> PhixsChannels:
    """Give the target channels of an ion, with the default options of the downsample."""
    args = phixs_args()
    return PhixsChannels(
        quantumnumbers,
        reducedtables,
        thresholds_ryd,
        args.optimaltemperature,
        args.phixsnuincrement,
        args.phixsinterpolation,
    )


def artis_recombination_integral(values: np.ndarray, threshold_ryd: float, args: argparse.Namespace) -> float:
    """Integrate x^2 exp(-h nu_threshold (x - 1) / k T) times the cross section function of ARTIS, from the threshold to the last point.

    The function uses the grid and the constants of the package, and a quadrature rule. It calls
    nothing of phixs.py, so it is a check of phixs.recombination_point_weights().
    """
    x = output_xgrid(len(values), args.phixsnuincrement)[:-1]
    nodes, nodeweights = np.polynomial.legendre.leggauss(16)
    halfwidth = 0.5 * np.diff(x)[:, None]
    sample = 0.5 * (x[:-1] + x[1:])[:, None] + halfwidth * nodes
    exponent = h_over_kb_in_K_sec * ryd_to_hz * threshold_ryd / args.optimaltemperature
    thermal = sample**2 * np.exp(-exponent * (sample - 1.0))
    if args.phixsinterpolation == "classic":
        function = np.broadcast_to(np.asarray(values)[:-1, None], sample.shape)
    else:
        function = np.interp(sample, x, values)
    return float(np.sum(function * thermal * halfwidth * nodeweights))


def expected_route_merge(
    reduced: list[np.ndarray],
    thresholds_ryd: list[float],
    args: argparse.Namespace,
    fractioncut: float = PHIXS_TARGET_FRACTION_CUT,
) -> tuple[list[int], np.ndarray, np.ndarray, dict[int, float]]:
    """Give the result that combine_phixs_routes_by_rate() must give for open routes with a recombination integral.

    The result is the kept routes, their fractions, the table, and the fraction of each dropped
    route when the cut removed it. The fraction of a target times the table has the recombination
    integral of the reduced table of the target. The cut repeats until each fraction is above it.
    """
    integrals = [
        artis_recombination_integral(table, threshold, args)
        for table, threshold in zip(reduced, thresholds_ryd, strict=True)
    ]
    kept = list(range(len(reduced)))
    dropped: dict[int, float] = {}
    while True:
        shape = np.sum([reduced[index] for index in kept], axis=0)
        raw = np.array(
            [integrals[index] / artis_recombination_integral(shape, thresholds_ryd[index], args) for index in kept]
        )
        fractions = raw / raw.sum()
        below = {
            index: float(fraction)
            for index, fraction in zip(kept, fractions, strict=True)
            if fraction < fractions.max() and fraction <= fractioncut
        }
        if not below:
            return kept, fractions, shape * raw.sum(), dropped
        dropped |= below
        kept = [index for index in kept if index not in below]


def upsilon_dict(dfupsilon: pl.DataFrame) -> dict[tuple[int, int], float]:
    """Convert a frame of base.upsilon_schema to a dict keyed by the pair of level ids, for a short comparison.

    The dict keeps one value for each pair, so the function first checks the schema and that each pair has one row.
    """
    assert dfupsilon.schema == upsilon_schema
    upsilons = {(lower, upper): upsilon for lower, upper, upsilon in dfupsilon.iter_rows()}
    assert len(upsilons) == dfupsilon.height
    return upsilons


def test_interpret_term():
    """get_term_as_tuple() reads the LS term from a level name, and reports unknown for an unreadable name."""
    assert readhillierdata.get_term_as_tuple("3d5(6S)4s(7S)4d6De") == (6, 2, 0)
    assert readhillierdata.get_term_as_tuple("3d6_3P2e") == (3, 1, 0)

    # a name with no L character must report "unknown", not raise UnboundLocalError
    for unreadable in ("e2x", "o12", "3d5", "12"):
        assert readhillierdata.get_term_as_tuple(unreadable) == (-1, -1, -1)

    # The only L character can belong to a parenthesised parent term. A report of '(4D)' would
    # describe the parent and not this level, so the term is unreadable. The trailing 'o' still
    # gives the parity.
    assert readhillierdata.get_term_as_tuple("3d5(4D)4po[3]") == (-1, -1, 1)
    assert readhillierdata.get_term_as_tuple("3d4(3P2)4po[1/2]") == (-1, -1, 1)

    # an L character at index 0 leaves no room for the multiplicity. config[-1] would then wrap
    # round to the end of the name and read some unrelated character as the multiplicity
    assert readhillierdata.get_term_as_tuple("S2") == (-1, -1, -1)
    assert readhillierdata.get_term_as_tuple("P2") == (-1, -1, -1)


def test_get_level_parity():
    """A CMFGEN level's parity comes from its 'e'/'o' suffix, and merged levels have none at all."""
    get_level_parity = readhillierdata.get_level_parity

    # the 'e'/'o' suffix, which is what nearly every name carries
    assert get_level_parity("1s2_1Se") == 0
    assert get_level_parity("2p_2Po") == 1
    assert get_level_parity("3d5(6S)4s(7S)4d6De") == 0

    # intermediate-coupling names, where the only term letter belongs to the parent term in
    # parentheses. A read of the term instead of the suffix leaves these with no parity at all,
    # and then any two of them wrongly compare equal.
    assert get_level_parity("3d5(4D)4po[3]") == 1
    assert get_level_parity("3d4(3P2)4po[1/2]") == 1
    assert get_level_parity("3d6(3P2)4pbo[5/2]") == 1

    # no suffix: sum l over the orbitals instead
    assert get_level_parity("5s2.5p5") == 1  # 0*2 + 1*5
    assert get_level_parity("3s23p63d7(4F)") == 0  # 0*2 + 1*6 + 2*7, the parent term skipped

    # ...and where there is no suffix and no readable orbital either, there is no parity
    assert get_level_parity("Eqv st (0S ) 0s  a4P") < 0

    # Levels that merge sub-levels of both parities have no parity to read, and must not get one.
    # '1___' and '13___' hold every l of that n (g = 2n^2). '8SNG' and '8TRP' are He I's merged
    # singlets and triplets. 'w' and 'z' are merge markers for the high-l orbitals of a shell.
    for merged in ("1___", "2___", "13___", "8SNG", "8TRP", "2s2_29w_2W", "10z_2Z", "2s2_2p3(4So)5z_5Z"):
        assert get_level_parity(merged) < 0


def test_has_merged_orbital():
    """Merge markers are orbital letters that stand for several l at once: w and z, or a letter with l >= n."""
    assert has_merged_orbital("2s2_13w_2W")  # w is a merge marker at any n
    assert has_merged_orbital("10z_2Z")  # z too
    assert has_merged_orbital("2s2_2p3(4So)5z_5Z")

    assert not has_merged_orbital("3d6(5D)10d_5Pe")  # 10d is a real orbital, l=2 < n=10
    assert not has_merged_orbital("2p_2Po")
    assert not has_merged_orbital("3d7(4F)6d_5Pbe")

    # has_merged_orbital() cannot judge a token with no principal quantum number. n would default
    # to 0, and then l >= n holds for every orbital letter. That would call the whole configuration
    # merged and discard the parity that these names state with their 'o'.
    for hasnon in ("3d8(2H)sp_2Go", "3d2(2D)sp_4Fo", "3d7(a2D)4sep_4Fo", "SEJ_s6p_7Fo", "3s2_3p_nd_a3Po"):
        assert not has_merged_orbital(hasnon)
        assert readhillierdata.get_level_parity(hasnon) == 1

    # ...while a real merge marker still wins over an 'e'/'o' suffix, because the level really
    # does span both parities. Al XI names one: '10z_2Zo', g=168.
    assert has_merged_orbital("10z_2Zo")
    assert readhillierdata.get_level_parity("10z_2Zo") < 0


def test_get_parity_from_multi_orbital_token():
    """A digit-letter-letter run is one token that holds two orbitals that share a principal number."""
    # '4sp(3P)_7Po' splits to the token '4sp', i.e. 4s and 4p: l = 0 + 1 is odd, which matches the 'o'.
    # A read of only the first letter, with the rest as an occupation, raises on int('p').
    assert get_config_parity("4sp(3P)_7Po") == 1
    assert readhillierdata.get_level_parity("4sp(3P)_7Po[2]") == 1


def test_get_config_parity():
    """Parity is the sum of l over the occupied orbitals, and the sum skips parent terms and merge markers."""
    # sum of l over the occupied orbitals, mod 2
    assert get_config_parity("3d64s2") == 0  # 2 * 6 = 12
    assert get_config_parity("5s2.5p5") == 1  # 0 * 2 + 1 * 5 = 5

    # parent terms in parentheses are not occupied orbitals, so the parser must skip them, not parse them
    assert get_config_parity("3s23p63d7(4F)") == 0  # 0*2 + 1*6 + 2*7 = 20
    assert get_config_parity("3d6(5D)4s_6De") == 0  # 2 * 6 = 12

    # closed shells with two-digit occupations: a truncated read of '4f1' would give the
    # wrong (odd) parity here. 3*14 is even, but 3*1 is odd
    assert get_config_parity("4f145d96s2") == 0  # 3*14 + 2*9 + 0 = 60

    # CMFGEN packs a shell's high-l levels into one level whose orbital letter is a merge marker
    # (w or z), not a real l. It spans several l of both parities, so only the real orbitals
    # decide the parity.
    assert get_config_parity("2s2_2p3(4So)5z_5Z") == 1  # 2s2 + 2p3 = 3, the 5z contributes none
    assert get_config_parity("2s2_13w_2W") == 0  # 2s2 = 0, the 13w contributes none

    # When the parser reads a bare configuration as a name with a term, it takes the configuration
    # for the term, and no orbitals come back. The sum is then empty, and 0 is a real parity that
    # would be the wrong answer. It is right for '3d7' (2 * 7 = 14) only by coincidence, and wrong
    # for '5p3' (1 * 3 = 3, odd). None says so instead. Callers with a bare configuration pass
    # hasterm=False, below.
    assert interpret_configuration("3d7")[0] == []
    assert get_config_parity("3d7") is None
    assert get_config_parity("5p3") is None


def test_parity_of_a_bare_configuration():
    """A name with no term is all configuration, and adf04 writes its orbitals in upper case."""
    # the whole string is orbitals, so the parser loses nothing off the end and odd reads as odd
    assert get_config_parity("3d7", hasterm=False) == 0  # 2 * 7 = 14
    assert get_config_parity("5s2", hasterm=False) == 0  # 0 * 2
    assert get_config_parity("5p3", hasterm=False) == 1  # 1 * 3
    assert get_config_parity("2p", hasterm=False) == 1  # a lone orbital with no occupation

    # ADAS adf04 configurations: upper case, space separated, with the level's own index in
    # brackets at the end. The strip of a term also removed the last orbital, '4P1', so every level
    # of FeIII.adf04 came out even. 3s2 3p6 3d5 4p1 is 0 + 6 + 10 + 1 = 17, odd.
    assert get_config_parity("3S2 3P6 3D5 4P1   (1)", hasterm=False) == 1
    assert get_config_parity("3S2 3P6 3D6   (5)", hasterm=False) == 0  # 0 + 6 + 12 = 18
    assert interpret_configuration("3S2 3P6 3D5 4P1   (1)", hasterm=False)[0] == [
        "3S2",
        "3P6",
        "3D5",
        "4P1",
        "(1)",
    ]

    # ...but upper case is only an orbital where there is no term to confuse it with. With a term
    # the case still matters. '8SNG' is He I's merged singlets, not an 8s orbital. The parent term
    # left over from '3d4(3H)s44p_x3Io' is not a merge marker.
    assert get_config_parity("8SNG") is None
    assert readhillierdata.get_level_parity("8SNG") < 0
    assert readhillierdata.get_level_parity("3d4(3H)s44p_x3Io[6]") == 1


def test_interpret_configuration():
    """Level names split into orbitals and term, including the ambiguous two-digit n and occupation cases."""
    assert interpret_configuration("3d7(4F)6d_5Pbe") == (["3d7", "(4F)", "6d"], 5, 1, 2, -1)
    assert interpret_configuration("3d6(5D)6d4Ge[9/2]") == (["3d6", "(5D)", "6d"], 4, 4, 0, -1)
    assert interpret_configuration("3d6(3G)4s4p_w5Go[4]") == (["3d6", "(3G)", "4s", "4p"], 5, 4, 1, 4)
    assert interpret_configuration("Eqv st (0S ) 0s  a4P") == ([], 4, 1, 0, 1)
    assert interpret_configuration("3d6    (5D ) 4p  z6Do") == (["3d6", "(5D)", "4p"], 6, 2, 1, 1)
    assert interpret_configuration("3d7b2Fe") == (["3d7"], 2, 3, 0, 2)
    assert interpret_configuration("3d6_3P2e") == (["3d6"], 3, 1, 0, -1)

    # the parser reads a two-digit principal quantum number as such when the orbital has no
    # occupation number, because then nothing else can own the digits
    assert interpret_configuration("3d6(5D)10d_5Pe") == (["3d6", "(5D)", "10d"], 5, 1, 0, -1)

    # ...and also with an occupation number, when the digits cannot belong to a preceding
    # orbital (start of string, or right after a parent term)
    assert interpret_configuration("10d1_2De") == (["10d1"], 2, 2, 0, -1)
    assert interpret_configuration("3d6(5D)10d1_5Pe") == (["3d6", "(5D)", "10d1"], 5, 1, 0, -1)

    # a digit followed by two letters keeps the digit with the letters. The parser treats '4sp' as
    # an orbital plus an occupation, which is how the code handled this malformed Hillier name before
    assert interpret_configuration("4sp(3P)_7Po[2]") == (["4sp", "(3P)"], 7, 1, 1, -1)

    # the parser always reads an orbital with a SINGLE-digit occupation with a single-digit n.
    # '3d14s2' is really ambiguous, and the occupation-1 read is the common one
    assert interpret_configuration("3d14s2_2De") == (["3d1", "4s2"], 2, 2, 0, -1)

    # ...but trailing digits after the orbital letter are the occupation. Closed d and f shells
    # with TWO-digit occupations are unambiguous and must keep both digits
    assert interpret_configuration("3d104s_3De") == (["3d10", "4s"], 3, 2, 0, -1)
    assert interpret_configuration("3d104s2_1Se") == (["3d10", "4s2"], 1, 0, 0, -1)
    assert interpret_configuration("4d105s1_2Se") == (["4d10", "5s1"], 2, 0, 0, -1)
    assert interpret_configuration("4f145d106s2_1Se") == (["4f14", "5d10", "6s2"], 1, 0, 0, -1)


def test_hydrogenic_phixs():
    """Hydrogenic cross sections match reference values for the n=1 and n=5 shells."""
    rhd.read_hyd_phixsdata()
    # each interval of the U grid of a CMFGEN table becomes this count of intervals in the output table
    subintervals = rhd.hydrogenic_subintervals_per_interval

    oneryd_lambda_angstrom = hc_in_ev_angstrom / ryd_to_ev
    expected_n1 = np.array(
        [
            [1.0, 6.30341644],
            [1.1, 4.88284569],
            [1.21, 3.77314939],
            [1.331, 2.90845266],
            [1.4641, 2.23644386],
            [1.61051, 1.71560775],
            [1.771561, 1.31303106],
            [1.9487171, 1.00268611],
            [2.1435888, 0.76405918],
            [2.35794768, 0.58102658],
        ]
    )

    phixstable_nl = rhd.get_hydrogenic_nl_phixstable(oneryd_lambda_angstrom, 1, 0, 0)
    assert np.allclose(expected_n1, phixstable_nl[::subintervals][:10], rtol=1e-3)

    phixstable_n = rhd.get_hydrogenic_n_phixstable(oneryd_lambda_angstrom, 1)
    assert np.allclose(expected_n1, phixstable_n[::subintervals][:10], rtol=1e-3)

    oneryd_lambda_angstrom = hc_in_ev_angstrom / (5**2 * ryd_to_ev)
    expected_n5 = np.array(
        [
            [2.50000000e01, 5.91880525e-02],
            [2.75000000e01, 4.48991991e-02],
            [3.02500000e01, 3.40407216e-02],
            [3.32750000e01, 2.57948374e-02],
            [3.66024999e01, 1.95370282e-02],
            [4.02627499e01, 1.47907913e-02],
            [4.42890249e01, 1.11930170e-02],
            [4.87179274e01, 8.46718091e-03],
            [5.35897201e01, 6.40292666e-03],
            [5.89486921e01, 4.84036618e-03],
        ]
    )
    phixstable_nl = rhd.get_hydrogenic_nl_phixstable(oneryd_lambda_angstrom, 5, 0, 4)
    assert np.allclose(expected_n5, phixstable_nl[::subintervals][:10], rtol=1e-3)

    phixstable_n = rhd.get_hydrogenic_n_phixstable(oneryd_lambda_angstrom, 5)
    assert np.allclose(expected_n5, phixstable_n[::subintervals][:10], rtol=1e-3)

    # Between two table points, CMFGEN interpolates log10(sigma) of each l linearly in log10(U), and
    # the Gaunt factor of a shell linearly in log10(U). The downsample joins the points of a table
    # with straight lines. In the middle of a table interval, a line between two table points is
    # 1.4% above a cross section near nu^-3. A line between two points of the refined grid is 1.4e-4 above it.
    for table in (phixstable_nl, phixstable_n):
        u_values = table[:, 0] / table[0, 0]
        assert np.allclose(u_values[1:] / u_values[:-1], 1.1 ** (1 / subintervals), rtol=1e-6)
        local_exponent = np.log(table[subintervals, 1] / table[0, 1]) / np.log(u_values[subintervals])
        assert table[subintervals // 2, 1] == pytest.approx(
            table[0, 1] * u_values[subintervals // 2] ** local_exponent, rel=2e-3
        )
        midpoint_of_table_line = 0.5 * (table[0, 1] + table[subintervals, 1])
        assert (
            midpoint_of_table_line / np.interp(0.5 * (u_values[0] + u_values[subintervals]), u_values, table[:, 1])
            > 1.005
        )


def test_interpolate_on_refined_grid_has_a_log_mode_and_a_linear_mode():
    """The cross sections and the U grid use the log mode, and the Gaunt factor uses the linear mode."""
    subintervals = rhd.hydrogenic_subintervals_per_interval
    table_values = np.array([1.0, 100.0, 1.0])
    fraction = (subintervals // 2) / subintervals

    log_mode = rhd.interpolate_on_refined_grid(table_values, log_values=True)
    assert len(log_mode) == 2 * subintervals + 1
    assert log_mode[::subintervals].tolist() == [1.0, 100.0, 1.0]
    assert log_mode[subintervals // 2] == pytest.approx(100.0**fraction, rel=1e-12)

    linear_mode = rhd.interpolate_on_refined_grid(table_values, log_values=False)
    assert linear_mode[::subintervals].tolist() == [1.0, 100.0, 1.0]
    assert linear_mode[subintervals // 2] == pytest.approx(1.0 + 99.0 * fraction, rel=1e-12)

    assert np.array_equal(rhd.refined_u_grid(table_values), log_mode)


def test_hydrogenic_nl_phixs_offset_type8():
    """CMFGEN cross section type 8 (modified hydrogenic split l).

    Pinned against the SUB_PHOT_GEN type-8 branch in CMFGEN's newsubs/sub_phot_gen.f:

        IF(FREQ_VEC(I) .GE. EDGE+CROSS_A(LMIN+3))THEN
          U=FREQ_VEC(I)/(EDGE+CROSS_A(LMIN+3))
          X=LOG10(U) ... interpolate log10(BF_L_CROSS) linearly in X ...
          SUM=SUM/ZION/ZION
          PHOT(I)=PHOT(I) + SUM/((LEND-LST+1)*(LEND+LST+1))
    """
    from artisatomic.base import h_in_ev_seconds

    rhd.read_hyd_phixsdata()

    # real Fe II parameters from FE/II/10sep16/phot_op.dat: n=4, l=1, nu_o=0.88936
    threshold_ev, n, l_start, l_end, nu_o, zion = 7.90, 4, 1, 1, 0.88936, 2
    lambda_angstrom = hc_in_ev_angstrom / threshold_ev
    e_o_ev = nu_o * 1e15 * h_in_ev_seconds

    phixstable = rhd.get_hydrogenic_nl_phixstable(lambda_angstrom, n, l_start, l_end, nu_o=nu_o, zion=zion)

    energy_ev = phixstable[:, 0] * ryd_to_ev
    below_offset_edge = energy_ev < threshold_ev + e_o_ev

    # zero everywhere below the offset edge, including at the true threshold
    assert below_offset_edge[0]
    assert np.all(phixstable[below_offset_edge, 1] == 0.0)
    # a step at the offset edge: a row of zero and a row of the value at U = 1, both at the edge
    stepindex = int(np.flatnonzero(~below_offset_edge)[0])
    assert energy_ev[stepindex] == pytest.approx(threshold_ev + e_o_ev)
    assert energy_ev[stepindex + 1] == energy_ev[stepindex]
    assert phixstable[stepindex, 1] == 0.0
    # and non-zero from the upper row of the step on
    assert np.all(phixstable[stepindex + 1 :, 1] > 0.0)

    # independent reimplementation of the CMFGEN branch
    grid = rhd.hyd_phixs_energygrid_ryd[n, l_start]
    u_grid = grid / grid[0]  # not in-place: the module-global table must stay untouched
    sigma_table = np.zeros(len(u_grid))
    for l in range(l_start, l_end + 1):
        sigma_table += (2 * l + 1) * rhd.hyd_phixs[n, l]

    for index, en_ev in enumerate(energy_ev):
        if en_ev < threshold_ev + e_o_ev or index == stepindex:
            continue
        u = max(en_ev / (threshold_ev + e_o_ev), 1.0)
        expected = 10 ** np.interp(np.log10(u), np.log10(u_grid), np.log10(sigma_table))
        expected /= zion**2 * (l_end - l_start + 1) * (l_end + l_start + 1)
        assert np.isclose(phixstable[index, 1], expected, rtol=1e-10)

    # the offset must not change the energy grid: it still starts at the true threshold
    assert np.isclose(phixstable[0, 0], threshold_ev / ryd_to_ev, rtol=1e-10)

    # nu_o=None (type 2) must not see the offset and must not require zion
    type2 = rhd.get_hydrogenic_nl_phixstable(lambda_angstrom, n, l_start, l_end)
    assert type2[0, 1] > 0.0
    assert np.isclose(type2[0, 0], threshold_ev / ryd_to_ev, rtol=1e-10)


def test_hydrogenic_phixs_effective_charge_scaling():
    """A hydrogenic level of charge Z must have sigma_threshold = sigma_th(H, n=1) / Z**2.

    The H (Z=1) cases in test_hydrogenic_phixs() cannot detect a spurious extra factor of
    Z_eff**2, so check the scaling explicitly for Z > 1.
    """
    rhd.read_hyd_phixsdata()

    sigma_hydrogen_1s = rhd.get_hydrogenic_n_phixstable(hc_in_ev_angstrom / ryd_to_ev, 1)[0][1]

    for atomic_number in (1, 2, 3, 6, 26):
        for n in (1, 2, 5):
            # a hydrogenic level of charge Z and principal quantum number n ionises at Z**2 / n**2 Ryd
            threshold_ev = atomic_number**2 * ryd_to_ev / n**2
            phixstable = rhd.get_hydrogenic_n_phixstable(hc_in_ev_angstrom / threshold_ev, n)

            # Kramers (1923, Phil. Mag., 46, 836-871, doi:10.1080/14786442308565244):
            # sigma_threshold = 7.91 Mb * n / Z**2 * g_bf, and g_bf at threshold
            # depends only on n. A comparison at the same n therefore leaves a ratio of exactly n / Z**2
            same_n_hydrogen = rhd.get_hydrogenic_n_phixstable(hc_in_ev_angstrom / (ryd_to_ev / n**2), n)
            assert np.isclose(phixstable[0][1], same_n_hydrogen[0][1] / atomic_number**2, rtol=1e-6)

        # the n=1 threshold cross section must fall exactly as 1 / Z**2
        threshold_ev = atomic_number**2 * ryd_to_ev
        phixstable = rhd.get_hydrogenic_n_phixstable(hc_in_ev_angstrom / threshold_ev, 1)
        assert np.isclose(phixstable[0][1], sigma_hydrogen_1s / atomic_number**2, rtol=1e-6)


def test_match_hydrogenic_phixs_is_not_double_scaled():
    """match_hydrogenic_phixs() must not rescale the table returned by get_hydrogenic_n_phixstable().

    get_hydrogenic_n_phixstable() already contains the effective-charge scaling. A second
    factor of Z_eff**2 would suppress every cross section (a factor of ~20 for a typical
    E_th = 11 eV, n = 5 valence level).
    """
    rhd.read_hyd_phixsdata()

    # a single hydrogenic n=1 level of a Z=2 ion: threshold is 4 Ryd, so sigma_th = 6.307 / 4 Mb
    ionization_energy_ev = 4 * ryd_to_ev
    dflevels = pl.DataFrame(
        {
            "levelid": [0],
            "energyabovegsinpercm": [0.0],
            "g": [2.0],
            "levelname": ["s1s  1S,enpercm=0.0,j=0.5"],
        }
    )
    args = phixs_args(nlevels_hydrogenic_for_unknown_phixs=100)

    crosssections, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=args,
        flog=io.StringIO(),
    )

    assert thresholds[0] == ionization_energy_ev
    assert targetfractions[0] == [(0, 1.0)]  # the upper ion's ground state

    expected_threshold_mb = rhd.get_hydrogenic_n_phixstable(hc_in_ev_angstrom / ionization_energy_ev, 1)[0][1]
    assert abs(expected_threshold_mb - 6.3067 / 4) < 1e-3  # exact hydrogenic value for He II 1s
    # the downsampled first point is a bin average, so allow a few percent
    assert abs(crosssections[0][0] / expected_threshold_mb - 1) < 0.05

    # match_hydrogenic_phixs() must skip a level above the ionisation energy, not divide by a negative threshold
    dflevels_unbound = pl.DataFrame(
        {
            "levelid": [0],
            "energyabovegsinpercm": [2 * ionization_energy_ev / hc_in_ev_cm],
            "g": [2.0],
            "levelname": ["s1s  1S,enpercm=0.0,j=0.5"],
        }
    )
    crosssections, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels_unbound,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=args,
        flog=io.StringIO(),
    )
    # NaN means "no threshold energy". The empty target list below makes write_phixs_data() skip the level.
    assert np.isnan(thresholds[0])
    assert targetfractions[0] == []
    assert np.all(crosssections[0] == 0.0)


def test_nlevels_hydrogenic_for_unknown_phixs_caps_the_level_count():
    """-nlevels_hydrogenic_for_unknown_phixs sets how many of the lowest levels get an estimate."""
    rhd.read_hyd_phixsdata()

    ionization_energy_ev = 4 * ryd_to_ev
    nlevels = 5
    dflevels = pl.DataFrame(
        {
            "levelid": list(range(nlevels)),
            # ascending, and all well below the ionisation energy, so the estimate skips none as unbound
            "energyabovegsinpercm": [i * 1000.0 for i in range(nlevels)],
            "g": [2.0] * nlevels,
            "levelname": ["s1s  1S,enpercm=0.0,j=0.5"] * nlevels,
        }
    )

    for nlevels_option, n_expected in ((0, 0), (2, 2), (nlevels + 10, nlevels)):
        args = phixs_args(nlevels_hydrogenic_for_unknown_phixs=nlevels_option)
        _, targetfractions, thresholds = match_hydrogenic_phixs(
            atomic_number=2,
            energy_levels=dflevels,
            ionization_energy_ev=ionization_energy_ev,
            ion_handler="kurucz",
            get_level_valence_n=readkuruczdata.get_level_valence_n,
            args=args,
            flog=io.StringIO(),
        )
        assert sum(bool(targets) for targets in targetfractions) == n_expected
        assert np.count_nonzero(~np.isnan(thresholds)) == n_expected

    # the lowest levels are the lowest by energy, not the first rows. With two unbound levels in
    # rows 1 and 2, a request for 3 gives the three bound levels in rows 0, 3 and 4
    unbound_percm = 2 * ionization_energy_ev / hc_in_ev_cm
    dflevels_partly_unbound = dflevels.with_columns(
        energyabovegsinpercm=pl.Series([0.0, unbound_percm, unbound_percm, 1000.0, 2000.0])
    )
    args = phixs_args(nlevels_hydrogenic_for_unknown_phixs=3)
    _, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels_partly_unbound,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=args,
        flog=io.StringIO(),
    )
    assert [bool(targets) for targets in targetfractions] == [True, False, False, True, True]

    # the limit bounds the levels considered, not the tables produced. The estimate skips an unbound
    # level among the lowest by energy, but that level still counts. A request for 4 here therefore
    # gives the same three
    args = phixs_args(nlevels_hydrogenic_for_unknown_phixs=4)
    _, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels_partly_unbound,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=args,
        flog=io.StringIO(),
    )
    assert np.count_nonzero(~np.isnan(thresholds)) == 3


def test_match_hydrogenic_phixs_takes_the_lowest_levels_by_energy():
    """A reader that keeps its file's order still gets the estimate for its lowest levels by energy."""
    rhd.read_hyd_phixsdata()
    ionization_energy_ev = 4 * ryd_to_ev
    # row 0 is the highest level and row 1 the ground state
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "energyabovegsinpercm": [5000.0, 0.0, 2500.0],
            "g": [2.0, 2.0, 2.0],
            "levelname": ["s1s  1S,enpercm=0.0,j=0.5"] * 3,
        }
    )
    _, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=phixs_args(nlevels_hydrogenic_for_unknown_phixs=2),
        flog=io.StringIO(),
    )
    assert [bool(targets) for targets in targetfractions] == [False, True, True]
    # each threshold belongs to its own level id, not to its position in the sorted order
    assert thresholds[1] == ionization_energy_ev
    assert thresholds[2] == pytest.approx(ionization_energy_ev - hc_in_ev_cm * 2500.0)
    assert np.isnan(thresholds[0])


def test_write_phixs_data_with_no_phixs_arrays():
    """A reader that found no photoionisation data must not make write_phixs_data() index off the end.

    resolve_photoion_targetfractions() fills a target list for every level whenever the reader supplied none, and
    readhillierdata.get_photoiontargetfractions() gives at least the ground state to every level
    that has a target configuration list. If the
    reader also left the cross section and threshold arrays empty, the level ids from those target
    lists have nothing behind them.
    """
    args = phixs_args()
    flog = io.StringIO()
    fphixs = io.StringIO()

    write_phixs_data(
        fphixs,
        atomic_number=26,
        ion_stage=1,
        photoionization_crosssections=np.empty((0, args.nphixspoints)),
        photoionization_targetfractions=[[(0, 1.0)] for _ in range(3)],
        photoionization_thresholds_ev=np.empty(0),
        args=args,
        flog=flog,
    )

    assert not fphixs.getvalue()
    assert "artisatomic writes 0 cross section tables to phixsdata_v2.txt." in flog.getvalue()


def make_iondata(ion_stage, is_top_ion, targetfractions=None, targetconfigs=None):
    """Build a minimal single-level IonData, with the source line that each comment block needs."""
    from artisatomic.base import COMMENT_TABLES
    from artisatomic.iondata import IonData

    return IonData(
        comments={table: [f"source: the source of the {table} test data"] for table in COMMENT_TABLES},
        ion_stage=ion_stage,
        handler="cmfgen",
        is_top_ion=is_top_ion,
        ionization_energy_ev=10.0,
        dfenergylevels=pl.DataFrame(
            {
                "levelid": [0],
                "energyabovegsinpercm": [0.0],
                "g": [9.0],
                "levelname": [f"gs{ion_stage}"],
            }
        ),
        dftransitions=pl.DataFrame(),
        dfupsilon=upsilon_frame({}),
        photoion_targetconfigs=targetconfigs,
        photoionization_crosssections=np.empty((0, 100)),
        photoionization_targetfractions=targetfractions if targetfractions is not None else [],
        photoionization_thresholds_ev=np.empty(0),
    )


def test_resolve_photoion_targetfractions(tmp_path: Path):
    """Each non-top ion gets its targets resolved against the next ion up; the top ion gets none."""
    from artisatomic.iondata import resolve_photoion_targetfractions

    # The lower ion names the second level of the upper ion as its only target configuration.
    # Level id 0 is the result for a name with no match, so it cannot show that the name matched.
    lower = make_iondata(1, is_top_ion=False, targetconfigs=[[("ex2", 1.0)]])
    upper = make_iondata(2, is_top_ion=True)
    upper.dfenergylevels = pl.DataFrame(
        {"levelid": [0, 1], "energyabovegsinpercm": [0.0, 100.0], "g": [9.0, 5.0], "levelname": ["gs2", "ex2"]}
    )
    resolve_photoion_targetfractions([lower, upper], 26, tmp_path / "log.txt")

    assert lower.photoionization_targetfractions == [[(1, 1.0)]]
    # the top ion has no upper ion to photoionise to, so the resolver leaves it as the reader gave it
    assert upper.photoionization_targetfractions == []


def test_resolve_photoion_targetfractions_keeps_reader_supplied(tmp_path: Path):
    """An ion whose reader already gave per-level fractions (e.g. the hydrogenic estimate) keeps them."""
    from artisatomic.iondata import resolve_photoion_targetfractions

    # a target list the Hillier resolver would never produce, so an overwrite would be visible
    supplied = [[(7, 1.0)]]
    lower = make_iondata(1, is_top_ion=False, targetfractions=supplied, targetconfigs=[[("gs2", 1.0)]])
    resolve_photoion_targetfractions([lower, make_iondata(2, is_top_ion=True)], 26, tmp_path / "log.txt")

    assert lower.photoionization_targetfractions == supplied


def test_resolve_photoion_targetfractions_rejects_misordered_ions(tmp_path: Path):
    """The resolver rejects a list that is not one element's ions in ascending order.

    The resolver matches each ion against the next entry as its upper ion. A top ion anywhere but
    last therefore means that the matched levels belong to the wrong ion.
    """
    from artisatomic.iondata import resolve_photoion_targetfractions

    with pytest.raises(ValueError, match="ascending ion stage order"):
        resolve_photoion_targetfractions(
            [make_iondata(1, is_top_ion=True), make_iondata(2, is_top_ion=True)], 26, tmp_path / "log.txt"
        )

    # a list whose last ion is not the top ion lacks the upper ion that the last entry needs
    with pytest.raises(ValueError, match="ascending ion stage order"):
        resolve_photoion_targetfractions(
            [make_iondata(1, is_top_ion=False), make_iondata(2, is_top_ion=False)], 26, tmp_path / "log.txt"
        )


def test_write_output_files_rejects_unresolved_targetfractions(tmp_path):
    """The writer must reject an ion that still needs the resolver, not drop its cross sections.

    write_output_files() no longer resolves target fractions itself. For an ion with cross sections
    but no targets, write_phixs_data() would silently skip every one of its tables.
    """
    from artisatomic.output import write_output_files

    tmpargs = phixs_args(output_folder=str(tmp_path))
    lower = make_iondata(1, is_top_ion=False)
    lower.photoionization_crosssections = np.zeros((1, 100))

    with pytest.raises(ValueError, match="call resolve_photoion_targetfractions"):
        write_output_files(26, [lower, make_iondata(2, is_top_ion=True)], tmpargs)

    # an ion with target channels has zero cross sections and no targets until the resolve pass fills them
    channelfolder = tmp_path / "channels"
    channelfolder.mkdir()
    channelion = make_iondata(1, is_top_ion=False)
    channelion.photoionization_crosssections = np.zeros((1, 100))
    channelion.photoion_channels = make_phixs_channels([(4, 3, 9, 0)], {0: {0: np.ones(100)}}, {0: {0: 1.0}})
    with pytest.raises(ValueError, match="call resolve_photoion_targetfractions"):
        write_output_files(
            26, [channelion, make_iondata(2, is_top_ion=True)], phixs_args(output_folder=str(channelfolder))
        )


def test_resolve_photoion_targetfractions_fills_the_ion_from_the_target_channels(tmp_path: Path):
    """The resolve pass fills the cross sections and the targets from the target channels."""
    from artisatomic.iondata import resolve_photoion_targetfractions

    lower = make_iondata(1, is_top_ion=False)
    lower.photoionization_crosssections = np.zeros((1, 3))
    lower.photoion_channels = make_phixs_channels([(4, 3, 9, 0)], {0: {0: np.ones(3)}}, {0: {0: 1.0}})
    upper = make_iondata(2, is_top_ion=True)
    upper.dfenergylevels = pl.DataFrame(
        {"levelid": [0], "energyabovegsinpercm": [0.0], "g": [10.0], "levelname": ["3d7_a4Fe[9/2]"], "j": [4.5]}
    )
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_photoion_targetfractions([lower, upper], 27, tmp_path / "log.txt")
    assert lower.photoionization_targetfractions == [[(0, 1.0)]]
    assert lower.photoionization_crosssections.tolist() == [[1.0, 1.0, 1.0]]
    # a second pass changes nothing, and the log file gets no second section for the ion
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_photoion_targetfractions([lower, upper], 27, tmp_path / "log.txt")
    assert lower.photoionization_targetfractions == [[(0, 1.0)]]
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").count("photoionisation targets:") == 1


def read_phixs_tables_of_one_level(
    monkeypatch, tables: list[np.ndarray], args, tablename: str = "ground", flog: IonLog | None = None
) -> tuple[PhixsData, str]:
    """Run read_phixs_tables() on one level with one synthetic raw table for each route.

    The fake read_file() stores the tables under tablename, so no file is read. The level has the
    name "ground". The ion gets one phot file for each table. Give an IonLog to get the comment lines.
    The result is the PhixsData record and the log text.
    """
    ionfiles = readhillierdata.ions_data[8, 1]
    photfilenames = tuple(f"phot_data_{chr(ord('A') + filenum)}" for filenum in range(len(tables)))
    monkeypatch.setitem(readhillierdata.ions_data, (8, 1), ionfiles._replace(photfilenames=photfilenames))

    def read_file(reader, filenum, _filename, _photfilename):
        reader.phixstables[filenum] = {tablename: tables[filenum]}
        reader.phixstargets[filenum] = f"target{filenum}"
        reader.phixs_type_levels[0].add(tablename)

    monkeypatch.setattr(rhd.PhotFileReader, "read_file", read_file)
    monkeypatch.setattr(rhd, "read_hyd_phixsdata", lambda: None)
    levels = pl.DataFrame({"levelname": ["ground"], "lambdaangstrom": [hc_in_ev_angstrom / ryd_to_ev]})
    if flog is None:
        flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        result = rhd.read_phixs_tables(8, 1, levels, args, flog)
    assert isinstance(flog.stream, io.StringIO)
    return result, flog.stream.getvalue()


@pytest.mark.parametrize(
    ("tablename", "zero_below_u", "expected"),
    [
        ("ground", 5.0, "1 cross section table is zero everywhere on the output energy grid. 0 level names have"),
        ("other", 0.0, "0 cross section tables are zero everywhere on the output energy grid. 0 level names"),
        ("ground", 0.0, None),
    ],
)
def test_read_phixs_tables_records_an_ion_with_no_table_in_adata(monkeypatch, tablename, zero_below_u, expected):
    """An ion whose phot files give no level a table gets a warning in the comment block of adata.txt.

    The output grid ends at u = 4. A table that is zero below u = 5 is therefore zero on the grid.
    A table under the name "other" has no level, and the level "ground" has no block. The ion of the
    last case gets a table and no warning.
    """
    args = phixs_args()
    assert output_xgrid(args.nphixspoints, args.phixsnuincrement)[-1] == pytest.approx(4.0)
    u = np.linspace(1.0, 6.0, 501)
    table = np.column_stack((u, np.where(u < zero_below_u, 0.0, u**-3)))
    flog = IonLog(io.StringIO())
    result, _log = read_phixs_tables_of_one_level(monkeypatch, [table], args, tablename=tablename, flog=flog)
    assert result.targetconfigs is not None
    warnings = [line for line in flog.comments["adata"] if line.startswith("WARNING")]
    if expected is None:
        assert result.targetconfigs[0] is not None
        assert warnings == []
        return
    assert result.targetconfigs == [None]
    assert len(warnings) == 1
    assert warnings[0].startswith("WARNING: This ion has no photoionisation table.")
    assert expected in warnings[0]
    nblocks = 0 if tablename == "ground" else 1
    assert f"{nblocks} level{'' if nblocks == 1 else 's'} {'has' if nblocks == 1 else 'have'} no block" in warnings[0]


@pytest.mark.parametrize("threshold_ratio", [0.5, 2.0])
@pytest.mark.parametrize("amplitudes", [(1.0, 1.0), (1.0, 3.0), (3.0, 1.0)])
@pytest.mark.parametrize("offset", [False, True])
def test_photoion_target_fractions_preserve_normalised_amplitudes(monkeypatch, threshold_ratio, amplitudes, offset):
    """Targets with the same normalised shape keep their amplitude ratio at different thresholds.

    With offset, both routes are zero below twice their first energy. The weights of the output
    bins depend on the absolute frequency, so the ratio holds to one percent and not exactly.
    """
    args = phixs_args()
    u = np.linspace(1.0, 6.0, 501)
    shape = u**-3
    if offset:
        shape[u < 2.0] = 0.0
    tables = [
        np.column_stack((u * threshold, amplitude * shape))
        for threshold, amplitude in zip((1.0, threshold_ratio), amplitudes, strict=True)
    ]

    result, _log = read_phixs_tables_of_one_level(monkeypatch, tables, args)
    assert result.targetconfigs is not None
    targets = result.targetconfigs[0]
    assert targets is not None
    assert [name for name, _ in targets] == ["target0", "target1"]
    fractions = [fraction for _, fraction in targets]
    assert fractions == pytest.approx(np.array(amplitudes) / sum(amplitudes), rel=1e-2)

    # the fraction of a target is the sum of the reduced table of its route over the total.
    # The shared table is the sum of the reduced tables of the two routes.
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    reduced = [reduce_phixs_tables_worker(args.optimaltemperature, xgrid, table) for table in tables]
    sums = [table.sum() for table in reduced]
    assert fractions == pytest.approx([tablesum / sum(sums) for tablesum in sums])
    np.testing.assert_allclose(result.crosssections[0], reduced[0] + reduced[1])


def test_photoion_target_fractions_offset_route(monkeypatch):
    """A route with an offset edge gets the fraction of its sum, and the shared table stays open.

    Both routes fall as u^-3. Route 1 is zero below u = 2. The output grid runs from u = 1 to
    u = 4, so the integrals are 15/32 and 3/32. The shared table is the sum of the two reduced
    tables, so it is open at u = 1. Before this rule, a comparison at the open edge of route 1
    read route 0 in its tail, and the table of route 1, zero below u = 2, went to both targets.
    """
    args = phixs_args()
    assert output_xgrid(args.nphixspoints, args.phixsnuincrement)[-1] == pytest.approx(4.0)
    u = np.linspace(1.0, 6.0, 5001)
    shape = u**-3
    tables = [np.column_stack((u, shape)), np.column_stack((2.0 * u, np.where(u < 2.0, 0.0, shape)))]

    result, log = read_phixs_tables_of_one_level(monkeypatch, tables, args)
    assert result.targetconfigs is not None
    targets = result.targetconfigs[0]
    assert targets is not None
    assert [name for name, _ in targets] == ["target0", "target1"]
    assert [fraction for _, fraction in targets] == pytest.approx([15 / 18, 3 / 18], rel=5e-2)
    assert result.crosssections[0][0] > 0.0
    assert "in 2 photoionisation files" in log
    assert "target0:" in log
    assert "target1:" in log


def test_photoion_target_fraction_at_repeated_open_edge(monkeypatch):
    """A route whose open edge repeats an energy after a zero row keeps its share of the total.

    C II 2s2_6s_2Se has such a tabulated table. A factor from one point at the edge is fragile
    there. A product that rounds to just below the edge reads the zero row through np.interp().
    """
    args = phixs_args()
    edge = 0.19199342756764298
    table = np.array([[0.14034607278336475, 0.0], [edge, 0.0], [edge, 1.372], [1.0, 0.1]])
    u = np.linspace(1.0, 6.0, 501)
    tables = [table, np.column_stack((u, u**-3))]
    result, log = read_phixs_tables_of_one_level(monkeypatch, tables, args)
    assert result.targetconfigs is not None
    targets = result.targetconfigs[0]
    assert targets is not None
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    sums = [reduce_phixs_tables_worker(args.optimaltemperature, xgrid, table).sum() for table in tables]
    assert sums[0] > 0.0
    assert [fraction for _, fraction in targets] == pytest.approx([tablesum / sum(sums) for tablesum in sums])
    # the values on their own, so that a worker that reads the zero row at the repeated edge fails
    assert [fraction for _, fraction in targets] == pytest.approx([0.85343, 0.14657], abs=1e-4)
    assert "so its levels get no table" not in log


def test_photoion_target_below_cut_drops_with_its_route(monkeypatch):
    """A target below 2% of the total leaves the target list, and its route leaves the table."""
    args = phixs_args()
    u = np.linspace(1.0, 6.0, 501)
    tables = [np.column_stack((u, u**-3)), np.column_stack((u, 0.005 * u**-3))]
    result, log = read_phixs_tables_of_one_level(monkeypatch, tables, args)
    assert result.targetconfigs is not None
    assert result.targetconfigs[0] == [("target0", 1.0)]
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    np.testing.assert_allclose(
        result.crosssections[0], reduce_phixs_tables_worker(args.optimaltemperature, xgrid, tables[0])
    )
    assert "The output drops the target target1 of ground. Its sum is at most 2% of the total." in log


def test_read_hyd_table_file_stops_for_a_file_that_ends_inside_a_table(tmp_path):
    """The energy grid has the size of the values, so a short last table would change the cross sections."""
    filepath = tmp_path / "hyd_l_data.dat"
    filepath.write_text("30 !Maximum principal quantum number\n\n1 0 3\n1.0 2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"ends inside the table \[1, 0\]"):
        rhd.read_hyd_table_file(str(filepath), "!L_ST_U", "!L_DEL_U")


def test_cmfgen_keeps_an_unsplit_level_when_the_collision_file_names_it_with_a_j(monkeypatch):
    """read_coldata() takes a line '5p_2Po[1/2]' as a line of the unsplit level '5p_2Po', so that level must stay."""
    if not Path(rhd.hillier_ion_folder(6, 4)).is_dir():
        pytest.skip("the CMFGEN atomic data is not present")
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = rhd.read_levels_and_transitions(6, 4, io.StringIO())
    groundname = dflevels["levelname"][0]
    targetname = "5p_2Po"
    assert targetname in dflevels["levelname"].to_list()
    original_parse = rhd.parse_transition_lines

    def parse_with_no_line_of_the_level(dflines, filename, flog):
        return original_parse(dflines, filename, flog).with_columns(
            pl.col(column).replace(targetname, groundname) for column in ("namefrom", "nameto")
        )

    monkeypatch.setattr(rhd, "parse_transition_lines", parse_with_no_line_of_the_level)
    for collisionnames, kept in ((set(), False), ({f"{targetname}[1/2]"}, True)):
        monkeypatch.setattr(rhd, "collision_file_level_names", lambda _z, _stage, names=collisionnames: names)
        with contextlib.redirect_stdout(io.StringIO()):
            _, dflevels, _ = rhd.read_levels_and_transitions(6, 4, io.StringIO())
        assert (targetname in dflevels["levelname"].to_list()) == kept


def test_cmfgen_keeps_a_level_when_the_collision_file_names_its_term(monkeypatch):
    """A collision row with no J goes to each J level of the term, so a level with no line must stay."""
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = rhd.read_levels_and_transitions(26, 2, io.StringIO())
    levelnames = dflevels["levelname"].to_list()
    groundname, targetname = levelnames[0], levelnames[-1]
    assert "[" in targetname
    original_parse = rhd.parse_transition_lines

    def parse_with_no_line_of_the_level(dflines, filename, flog):
        return original_parse(dflines, filename, flog).with_columns(
            pl.col(column).replace(targetname, groundname) for column in ("namefrom", "nameto")
        )

    monkeypatch.setattr(rhd, "parse_transition_lines", parse_with_no_line_of_the_level)
    for collisionnames, kept in ((set(), False), ({targetname.split("[")[0]}, True)):
        monkeypatch.setattr(rhd, "collision_file_level_names", lambda _z, _stage, names=collisionnames: names)
        with contextlib.redirect_stdout(io.StringIO()):
            _, dflevels, _ = rhd.read_levels_and_transitions(26, 2, io.StringIO())
        assert (targetname in dflevels["levelname"].to_list()) == kept


def test_read_phixs_tables_multiple_photoionisation_files():
    """The O I target fractions come from the sums of the reduced tables of the two routes.

    The mirror below reduces the raw tables itself and calls no helper of the reader. A change
    to the reader cannot pass unseen. The test checks the fractions and the shared table of every
    level with two routes, and it pins the fractions of two levels as literals. Both files go
    through one reader, so the second route keeps its excitation energy.
    """
    from artisatomic.phixs import reduce_phixs_tables

    ionfiles = readhillierdata.ions_data[8, 1]
    # checked before the expensive reads below, so a change here fails as itself
    assert len(ionfiles.photfilenames) == 2, f"O I is expected to have two phot files, got {ionfiles.photfilenames}"

    rhd.read_hyd_phixsdata()
    args = phixs_args()

    flog = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = rhd.read_levels_and_transitions(8, 1, flog)
        phixs = rhd.read_phixs_tables(8, 1, dflevels, args, flog)
    crosssections, targetconfigs = phixs.crosssections, phixs.targetconfigs
    assert targetconfigs is not None
    log = flog.getvalue()

    # the reader reports the duplicates and does not raise
    assert "has a cross section table in 2 photoionisation files" in log

    # every level that the reader read has a table, not only the ones from the first file
    assert all(
        np.any(crosssections[levelid])
        for levelid, targets in enumerate(targetconfigs)
        if targets is not None and len(targets) > 0
    )

    # the routes of every level, read the way read_phixs_tables() reads them
    levelnames = dflevels["levelname"].to_list()
    firstindex_of_name: dict[str, int] = {}
    firstindex_of_namenoj: dict[str, int] = {}
    for levelindex, levelname in enumerate(levelnames):
        firstindex_of_name.setdefault(levelname, levelindex)
        firstindex_of_namenoj.setdefault(levelname.split("[")[0], levelindex)
    reader = rhd.PhotFileReader(
        8,
        1,
        2,
        dflevels["lambdaangstrom"].to_list(),
        firstindex_of_name,
        firstindex_of_namenoj,
        io.StringIO(),
        levelnames=levelnames,
    )
    wavelengths = dflevels["lambdaangstrom"].to_list()
    reduced_of_filenum = []
    for filenum, photfilename in enumerate(ionfiles.photfilenames):
        photpath = Path(rhd.hillier_ion_folder(8, 1), ionfiles.folder, photfilename)
        with contextlib.redirect_stdout(io.StringIO()):
            reader.read_file(filenum, photpath, photfilename)
        tables = {}
        for levelid, name in enumerate(levelnames):
            matchname = name if reader.j_splitting_on else name.split("[")[0]
            if matchname not in reader.phixstables[filenum]:
                continue
            table = reader.phixstables[filenum][matchname].copy()
            firstid = firstindex_of_name[name] if reader.j_splitting_on else firstindex_of_namenoj[matchname]
            edge_shift = (
                hc_in_ev_angstrom / wavelengths[levelid] - hc_in_ev_angstrom / wavelengths[firstid]
            ) / ryd_to_ev
            table[:, 0] *= (table[0, 0] + edge_shift) / table[0, 0]
            tables[levelid] = table
        reduced_of_filenum.append(
            reduce_phixs_tables(tables, args.optimaltemperature, args.nphixspoints, args.phixsnuincrement)
        )

    def expected_routes(levelid: int) -> list[tuple[str, float, np.ndarray]]:
        """Give the target, the factor and the reduced table of each open route of a level.

        The factor is the sum of the reduced table. A route with no reduced table or with an
        all-zero reduced table drops out here, as it does in the reader.
        """
        factors = []
        for filenum, reduced in enumerate(reduced_of_filenum):
            reducedtable = reduced.get(levelid)
            if reducedtable is None or not np.any(reducedtable):
                continue
            factors.append((reader.phixstargets[filenum], float(reducedtable.sum()), reducedtable))
        return factors

    levelids_in_both = [
        levelid
        for levelid in range(len(levelnames))
        if all(np.any(reduced.get(levelid, np.zeros(1))) for reduced in reduced_of_filenum)
    ]
    assert levelids_in_both, "expected O I levels with a cross section table in both phot files"

    for levelid in levelids_in_both:
        factors = expected_routes(levelid)
        assert len(factors) > 1, f"level {levelid}: expected a route in each of the two files"
        # the targets below the 2% cut drop out, and the rest normalise to one. The strongest
        # route always stays.
        factor_sum_nofilter = sum(value for _, value, _ in factors)
        largest = max(value for _, value, _ in factors)
        keptroutes = [
            (target, value, reducedtable)
            for target, value, reducedtable in factors
            if value == largest or value / factor_sum_nofilter > PHIXS_TARGET_FRACTION_CUT
        ]
        keptfactors = [(target, value) for target, value, _ in keptroutes]
        factor_sum = sum(value for _, value in keptfactors)
        expected_fractions = [(target, value / factor_sum) for target, value in keptfactors]

        targetlist = targetconfigs[levelid]
        assert targetlist is not None
        assert [target for target, _ in targetlist] == [target for target, _ in expected_fractions]
        assert [fraction for _, fraction in targetlist] == pytest.approx(
            [fraction for _, fraction in expected_fractions]
        )

        # the shared table is the sum of the reduced tables of the kept routes, after the 2% cut
        assert np.allclose(crosssections[levelid], sum(reducedtable for _, _, reducedtable in keptroutes), rtol=1e-10)

    # The fractions of two O I levels, as literals. The mirror above and the reader share the
    # raw tables. A literal is therefore the only check that a change to a shared helper cannot
    # move.
    # The two files give the 1Do level one cross section as a function of the ratio, scaled to
    # two edges. Its fractions differ from one half only through the bin weights. The 3Do level
    # has two different tables, so its fractions pin the rule.
    targetlist_1do = targetconfigs[levelnames.index("2s2_2p3(2Do)3s_1Do[2]")]
    assert targetlist_1do is not None
    assert [target for target, _ in targetlist_1do] == ["2s2_2p3_4So/2p^3_4So", "2s2_2p3_2Do"]
    assert [fraction for _, fraction in targetlist_1do] == pytest.approx([0.5, 0.5], abs=5e-4)
    targetlist_3do = targetconfigs[levelnames.index("2s2_2p3(2Do)3s_3Do[3]")]
    assert targetlist_3do is not None
    assert [target for target, _ in targetlist_3do] == ["2s2_2p3_4So/2p^3_4So", "2s2_2p3_2Do"]
    assert [fraction for _, fraction in targetlist_3do] == pytest.approx([0.96755, 0.03245], abs=5e-5)


def test_read_coldata_term_to_j_redistribution():
    """The reader must share a term-resolved effective collision strength over the J levels of BOTH terms.

    ARTIS forms the collisional excitation rate coefficient as proportional to upsilon_ij / g_i,
    so the invariant that makes the total term-to-term rate correct is

        sum_i sum_j upsilon_ij == upsilon_term,   upsilon_ij = upsilon_term * g_i/g_L * g_j/g_U

    O III has term-resolved collision data (col_data in OXY/III/19apr23) and a J-split level
    list, so it exercises the redistribution. Fe II names its collision transitions with J
    values, so its values must pass through unchanged.
    """
    import argparse
    import contextlib
    from collections import defaultdict

    args = argparse.Namespace(electrontemperature=5000)

    def read_ion(atomic_number, ion_stage):
        flog = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()):
            _, dflevels, _ = readhillierdata.read_levels_and_transitions(atomic_number, ion_stage, flog)
            upsilondict = upsilon_dict(readhillierdata.read_coldata(atomic_number, ion_stage, dflevels, args, flog))
        levelids_of_term = defaultdict(list)
        for levelid, levelname in enumerate(dflevels["levelname"]):
            levelids_of_term[levelname.split("[")[0]].append(levelid)
        return dflevels["g"].to_list(), upsilondict, levelids_of_term, flog.getvalue()

    gvalues, upsilondict, levelids_of_term, log = read_ion(8, 3)
    assert (
        "In 945 lines of the collision data file, a name with no J value gives a term with more than one J level."
        in log
    )

    lower_ids = levelids_of_term["2s2_2p2_3Pe"]  # J = 0, 1, 2 with g = 1, 3, 5
    upper_ids = levelids_of_term["2s_2p3_3Do"]
    assert [gvalues[i] for i in lower_ids] == [1.0, 3.0, 5.0]

    sums_from_lower = [
        sum(upsilondict[i, j] for j in upper_ids if upsilondict.get((i, j), -1.0) > 0.0) for i in lower_ids
    ]

    # the single value in the collision data file for this term pair
    upsilon_term = 5.791
    assert abs(sum(sums_from_lower) - upsilon_term) < 1e-3

    # and the reader splits it over the lower levels in proportion to g_i (1 : 3 : 5 out of g_L = 9)
    for g_lower, total in zip([1.0, 3.0, 5.0], sums_from_lower, strict=True):
        assert abs(total - upsilon_term * g_lower / 9.0) < 1e-3
    # and over the upper levels in proportion to g_j (7 : 5 : 3 out of g_U = 15), for each pair
    assert sorted(gvalues[j] for j in upper_ids) == [3.0, 5.0, 7.0]
    for i in lower_ids:
        for j in upper_ids:
            assert upsilondict[i, j] == pytest.approx(upsilon_term * gvalues[i] / 9.0 * gvalues[j] / 15.0, rel=1e-3)

    # Fe II collision data is already J-resolved, so every value passes through unscaled. The
    # first row of col_data, a6De[9/2] -> a6De[7/2], gives 3.230 in the T = 0.5e4 K column
    _, upsilondict_fe2, _, log = read_ion(26, 2)
    assert sum(1 for v in upsilondict_fe2.values() if v > 0.0) == 10601
    assert upsilondict_fe2[0, 1] == pytest.approx(3.23)
    assert "a term with more than one J level" not in log

    # the O II level list has levels with no J, but its collision data file names each level with its J
    _, _, _, log = read_ion(8, 2)
    assert "a term with more than one J level" not in log


def test_add_level_ids_forbidden_rejects_an_unknown_level_id():
    """A transition whose level id names no level must fail, not vanish in the inner join."""
    from artisatomic.output import add_level_ids_forbidden

    dflevels = pl.DataFrame({"levelid": [0, 1, 2], "levelname": ["a", "b", "c"], "parity": [0, 1, 0]})
    dftransitions = pl.DataFrame({"lowerlevel": [0, 0], "upperlevel": [1, 5], "A": [1.0, 1.0]})

    with pytest.raises(ValueError, match="1 transitions name a level id that is not one of the 3 levels"):
        add_level_ids_forbidden(dflevels, dftransitions)


def test_add_level_ids_forbidden_parity():
    """Equal parity means forbidden, but a null parity is absent and matches nothing, itself included."""
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2, 3, 4],
            "parity": [0, 1, None, None, 0],  # two real parities, two absent ones, then a repeat of 0
        },
        schema={"levelid": pl.Int64, "parity": pl.Int64},
    )
    dftransitions = pl.DataFrame(
        {
            "lowerlevel": [0, 0, 0, 2, 0],
            "upperlevel": [1, 2, 3, 3, 4],
            "A": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    forbidden = add_level_ids_forbidden(dflevels, dftransitions)["forbidden"].to_list()

    # even -> odd is permitted. A real parity never matches an absent one. Two absent ones do not
    # match each other either, which is the reason that null spells absence. Two real even ones
    # do match
    assert forbidden == [False, False, False, False, True]


def test_get_level_j():
    """get_level_j() reads J from the brackets at the end of a J-resolved CMFGEN level name."""
    get_level_j = readhillierdata.get_level_j

    assert get_level_j("3d6_a5De[4]") == 4.0
    assert get_level_j("3d5(4D)4po[9/2]") == 4.5
    assert get_level_j("3d4(3P2)4po[1/2]") == 0.5

    # a name with a brace and nothing after it gives J there; in pair coupling the brace holds
    # K and the trailing bracket is J. The last group is the one read, and both come out right.
    assert get_level_j("2s2_2p(2P<1/2>)4f_2{5/2}e") == 2.5
    assert get_level_j("2p5(2P*<1/2>)3d_2{3/2}o[1]") == 1.0

    # Not every trailing bracket is a J. Si X and S X number their levels there instead. g separates
    # the two cases, because J is only J where g == 2J + 1. A 3P term has no J = 3.
    assert get_level_j("2p3p3Pe[3]", g=5.0) is None
    assert get_level_j("2s2_2p3_4So[2]", g=4.0) is None
    assert get_level_j("3d6_a5De[4]", g=9.0) == 4.0

    # A term-resolved level has no J of its own, because its g counts every J of the term. A merged
    # level has no J either. The parser must not give either of them one.
    for noj in ("1___", "8SNG", "10z_2Zo", "2s2_2p3(4So)5z_5Z", "3d6(5D)4s_6De"):
        assert get_level_j(noj) is None


def test_add_level_ids_forbidden_delta_j():
    """E1 needs |dJ| <= 1 and forbids J=0 -> J=0, on a transition that carries no f."""
    # opposite parities throughout, so the Laporte rule can never fire and only dJ decides
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2, 3, 4],
            "parity": [0, 1, 0, 1, 0],
            "j": [1.0, 2.0, 3.0, 0.0, 0.0],
        },
        schema={"levelid": pl.Int64, "parity": pl.Int64, "j": pl.Float64},
    )
    # A = 0 marks the upsilon-only pairs, which no source called an electric dipole line
    dftransitions = pl.DataFrame(
        {
            "lowerlevel": [0, 0, 4, 0],
            "upperlevel": [1, 2, 3, 3],
            "A": [0.0, 0.0, 0.0, 0.0],
        }
    )
    result = add_level_ids_forbidden(dflevels, dftransitions)
    # the joins do not keep the row order, so read the answers back by transition
    forbidden = {(lo, up): f for lo, up, f in result[["lowerlevel", "upperlevel", "forbidden"]].iter_rows()}

    assert forbidden[0, 1] is False  # J 1 -> 2, dJ = 1
    assert forbidden[0, 2] is True  # J 1 -> 3, dJ = 2
    assert forbidden[4, 3] is True  # J 0 -> 0, forbidden even though dJ = 0
    assert forbidden[0, 3] is False  # J 1 -> 0, dJ = 1


def test_add_level_ids_forbidden_delta_j_yields_to_an_oscillator_strength():
    """A source that gives the transition an f says it is E1, and that beats the J labels.

    Some data sets disagree with themselves. CMFGEN's provisional F III set splits a term by a
    nominal 0.8 cm-1 and then shares the term's f over all the J pairs. It therefore lists dJ = 2
    lines with f as large as 0.116. To call those forbidden would give a strong line the forbidden
    collision approximation.
    """
    dflevels = pl.DataFrame(
        {"levelid": [0, 1], "parity": [1, 0], "j": [0.5, 2.5]},
        schema={"levelid": pl.Int64, "parity": pl.Int64, "j": pl.Float64},
    )
    dftransitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [3.4e9], "f": [0.116]})

    result = add_level_ids_forbidden(dflevels, dftransitions)

    # dJ = 2 breaks the rule, which the column records, but the f keeps the transition permitted
    assert result["breaksdeltaj"].to_list() == [True]
    assert result["forbidden"].to_list() == [False]

    # with no f and no A, the same pair comes out forbidden
    nof = dftransitions.with_columns(A=0.0).drop("f")
    assert add_level_ids_forbidden(dflevels, nof)["forbidden"].to_list() == [True]

    # A weak f is not evidence of an E1 line, so the J labels decide it. C IV lists
    # 2p_2Po[1/2] -> 3d_2De[5/2] at f = 2.7e-10. Its 108 cm-1 fine structure means that its J
    # labels are sound, so that line really is forbidden.
    weakf = dftransitions.with_columns(A=4.1, f=2.7e-10)
    assert add_level_ids_forbidden(dflevels, weakf)["forbidden"].to_list() == [True]


def test_log_deltaj_contradictions_reports_a_strong_line_of_equal_parity():
    """A wrong parity in a level name makes a strong line forbidden. Ar I of CMFGEN has such names."""
    from artisatomic.output import log_deltaj_contradictions

    dflevels = pl.DataFrame({"levelid": [0, 1, 2], "parity": [1, 1, 0], "j": [3.0, 4.0, 4.0]})
    dftransitions = pl.DataFrame({"lowerlevel": [0, 0], "upperlevel": [1, 2], "A": [1.5e6, 1.5e6], "f": [1.57, 1.57]})
    result = add_level_ids_forbidden(dflevels, dftransitions)
    assert result["forbidden"].to_list() == [True, False]
    flog = io.StringIO()
    log_deltaj_contradictions(flog, result, "Ar I")
    assert "1 transition of Ar I joins two levels of the same parity but carries f > 0.0001" in flog.getvalue()

    # a weak line of equal parity is an ordinary forbidden line, and an A value alone proves nothing
    for quiet in (dftransitions.with_columns(f=pl.lit(1.9e-5)), dftransitions.drop("f")):
        flog = io.StringIO()
        log_deltaj_contradictions(flog, add_level_ids_forbidden(dflevels, quiet), "Ar I")
        assert not flog.getvalue()


def test_log_deltaj_contradictions_judges_f_and_a_separately():
    """Only a transition strong enough to be E1 contradicts its own J labels.

    f has no units and an E1 line carries 1e-3 to 1. A is a rate in s-1 over many decades, and a
    forbidden line still reaches ~1e2. The same cut would therefore report every forbidden line
    with a reader-supplied A as a contradiction.
    """
    from artisatomic.output import log_deltaj_contradictions

    def warnings_for(dftransitions: pl.DataFrame) -> str:
        flog = io.StringIO()
        log_deltaj_contradictions(flog, dftransitions, "Test II")
        return flog.getvalue()

    breaksrule = {"lowerlevel": [0], "upperlevel": [1], "breaksdeltaj": [True]}

    # f: a strong line contradicts the labels, a forbidden line's own small f does not
    assert "WARNING" in warnings_for(pl.DataFrame({**breaksrule, "A": [3.4e9], "f": [0.116]}))
    assert not warnings_for(pl.DataFrame({**breaksrule, "A": [1.0e-2], "f": [1.9e-9]}))
    # ...and the quiet case is the one the rule now marks forbidden, so the two agree
    assert not warnings_for(pl.DataFrame({**breaksrule, "A": [4.1], "f": [2.7e-10]}))

    # A, where a forbidden line reaches 14 s-1 in the QUB Co III data and must stay quiet
    assert "WARNING" in warnings_for(pl.DataFrame({**breaksrule, "A": [1.9e8]}))
    assert not warnings_for(pl.DataFrame({**breaksrule, "A": [14.0]}))

    # a transition that keeps the rule is never reported, however strong it is
    assert not warnings_for(pl.DataFrame({**breaksrule, "breaksdeltaj": [False], "A": [1.9e8]}))

    # the Laporte rule keeps a transition between two levels of the same parity forbidden, so it
    # gets its own line and not the line that says "stay permitted"
    twokinds = pl.DataFrame(
        {
            "lowerlevel": [0, 0, 1],
            "upperlevel": [1, 2, 2],
            "breaksdeltaj": [True, True, True],
            "A": [1.9e8, 5.0e5, 2.0e6],
            "forbidden": [False, True, True],
        }
    )
    log = warnings_for(twokinds)
    assert "WARNING: 1 transition of Test II breaks the delta J rule" in log
    assert "so each such transition stays permitted" in log
    assert "WARNING: 2 transitions of Test II break the delta J rule but carry A > 100000 (largest 2e+06)" in log
    assert "the same parity, so the output writes it as forbidden" in log


def test_add_level_ids_forbidden_delta_j_needs_both_levels():
    """A level with no J turns off the dJ rule for its transitions. It does not undo the parities."""
    dflevels = pl.DataFrame(
        {"levelid": [0, 1, 2], "parity": [0, 1, 1], "j": [1.0, None, 5.0]},
        schema={"levelid": pl.Int64, "parity": pl.Int64, "j": pl.Float64},
    )
    dftransitions = pl.DataFrame({"lowerlevel": [0, 1], "upperlevel": [1, 2], "A": [0.0, 0.0]})

    # the first pair has no J to compare and two different parities, so nothing can call it
    # forbidden. The second pair shares a parity, which the missing J must not undo.
    assert add_level_ids_forbidden(dflevels, dftransitions)["forbidden"].to_list() == [False, True]

    # a frame with no j column at all behaves as it did before this code read J
    nojcol = dflevels.drop("j")
    assert add_level_ids_forbidden(nojcol, dftransitions)["forbidden"].to_list() == [False, True]


def test_add_level_ids_forbidden_treats_negative_parity_as_a_real_one():
    """Absence is null and only null, so a negative number is an ordinary parity that can match.

    Three readers used to spell "no parity" as the negated level id. That made level 0 come out as
    a real even parity, while no other level could match. Nothing may depend on negative numbers as
    a mark of absence any more. Two levels that share one are forbidden, like any other pair.
    """
    dflevels = pl.DataFrame({"levelid": [0, 1], "parity": [-7, -7]}, schema={"levelid": pl.Int64, "parity": pl.Int64})
    dftransitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [1.0]})

    assert add_level_ids_forbidden(dflevels, dftransitions)["forbidden"].to_list() == [True]


@pytest.mark.parametrize(
    ("parity", "dtype"),
    [
        ([None, None], pl.Int64),  # the canonical spelling of an absent parity
        ([float("nan"), float("nan")], pl.Float64),  # NaN compares equal to itself, so it must cast away
        (["1", "1"], pl.String),  # a reader that gives text where a whole number belongs
    ],
)
def test_add_level_ids_forbidden_unreadable_parity(parity, dtype):
    """A parity that is not a whole number means the level has none, not that it matches itself."""
    dflevels = pl.DataFrame({"levelid": [0, 1], "parity": parity}, schema={"levelid": pl.Int64, "parity": dtype})
    dftransitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [1.0]})

    forbidden = add_level_ids_forbidden(dflevels, dftransitions)["forbidden"].to_list()

    # a readable string parity is a real parity and still counts; the rest are unknown
    assert forbidden == [dtype == pl.String]


def test_readhillierdata_hydrogen_lyman_alpha_is_permitted():
    """H I is merged n-levels throughout, so nothing in it may come out forbidden.

    Every H I level has the name '<n>___' and holds every l of that n, so it has no definite parity.
    When the code treated those as a matching parity, all 435 H I transitions came out forbidden,
    Lyman alpha included. That is the strongest permitted line there is, and hi_osc.dat lists it
    with f = 0.4162.
    """
    _, dflevels, dftransitions = readhillierdata.read_levels_and_transitions(1, 1, io.StringIO())

    # no level has a parity that could match another's
    assert dflevels["parity"].is_null().all()

    dflevels = dflevels.with_row_index("levelid").with_columns(pl.col("levelid").cast(pl.Int64))
    dftransitions = add_level_ids_forbidden(dflevels, dftransitions)
    assert not any(dftransitions["forbidden"].to_list())

    lymanalpha = dftransitions.filter((pl.col("lowerlevel") == 0) & (pl.col("upperlevel") == 1))
    assert lymanalpha.height == 1
    assert lymanalpha["A"].item() == pytest.approx(4.696e8)
    assert not lymanalpha["forbidden"].item()


@pytest.fixture
def aoife_folder(tmp_path, monkeypatch):
    """Point the boyle reader to an empty folder for the AOIFE tables, with no HDF5 file.

    The fixture empties the cache of the reader before and after the test, so no table of another
    test stays in it.
    """
    from artisatomic import readboyledata

    datafolder = tmp_path / "aoife"
    datafolder.mkdir()
    monkeypatch.setattr(readboyledata, "boylefolder", tmp_path)
    monkeypatch.setattr(readboyledata, "hdf5path", tmp_path / "aoife.hdf5")
    monkeypatch.setattr(readboyledata, "datafolder", datafolder)
    readboyledata.read_aoife_table.cache_clear()
    yield datafolder
    readboyledata.read_aoife_table.cache_clear()


def aoife_tables(level_number_lower=(0.0, 1.0)):
    """Give the three AOIFE tables that the boyle reader reads, with three levels of He I.

    The levels_data table also has a level of He II and a level of hydrogen, which the reader must
    not read. The lines_data table gives the file indices of the levels as floats, as the AOIFE
    data set does.
    """
    return {
        "levels_data": pl.DataFrame(
            {
                "atomic_number": [2, 2, 2, 2, 1],
                "ion_number": [0, 0, 0, 1, 0],
                "level_number": [0, 1, 2, 0, 0],
                "energy": [0.0, 19.8196, 20.6158, 0.0, 0.0],
                "g": [1, 3, 1, 2, 2],
                "metastable": [False, True, False, False, False],
            }
        ),
        "lines_data": pl.DataFrame(
            {
                "line_id": [0, 1],
                "wavelength": [584.0, 10830.0],
                "atomic_number": [2, 2],
                "ion_number": [0, 0],
                "level_number_lower": list(level_number_lower),
                "level_number_upper": [2.0, 2.0],
                "A_ul": [1.8e9, 1.0e7],
            }
        ),
        # the ion_number of this table is the charge after the ionisation
        "ionization_data": pl.DataFrame(
            {"atomic_number": [2, 2, 1], "ion_number": [1, 2, 1], "ionization_energy": [24.587, 54.418, 13.598]}
        ),
    }


def test_readboyledata_reads_the_parquet_tables(aoife_folder):
    """The boyle reader reads the helium rows of the Parquet tables, and its levels have no parity.

    add_level_ids_forbidden() marks a transition forbidden when its two levels share a parity. The
    AOIFE data set supplies no parities. A null parity matches no other parity, so no transition
    comes out forbidden.
    """
    from artisatomic import readboyledata

    for name, table in aoife_tables().items():
        table.write_parquet(aoife_folder / f"{name}.parquet")

    ionization_energy_in_ev, energy_levels, transitions = readboyledata.read_levels_and_transitions(2, 1, io.StringIO())

    assert ionization_energy_in_ev == 24.587
    # the reader reads only the levels of He I
    assert [level.levelname for level in energy_levels] == ["level00000", "level00001", "level00002"]
    assert energy_levels[1].energyabovegsinpercm == 19.8196 / hc_in_ev_cm
    assert all(level.parity is None for level in energy_levels)
    assert transitions.select("lowerlevel", "upperlevel", "A").rows() == [(0, 2, 1.8e9), (1, 2, 1.0e7)]

    dflevels = leveltuples_to_pldataframe(pl.DataFrame(energy_levels))
    assert not any(add_level_ids_forbidden(dflevels, transitions)["forbidden"].to_list())
    assert transition_count_of_level(transitions, len(energy_levels))[2] == 2

    # He III is a bare nucleus, so the table has no row for it
    assert readboyledata.read_ionization_data(2, 3) == 999999.0


def test_readboyledata_rejects_a_fractional_file_index(aoife_folder):
    """A file index such as 1.5 stops the run. A cast to an integer would make it 1 without a message."""
    from artisatomic import readboyledata

    for name, table in aoife_tables(level_number_lower=(0.0, 1.5)).items():
        table.write_parquet(aoife_folder / f"{name}.parquet")

    with pytest.raises(ValueError, match="not a whole number"):
        readboyledata.read_levels_and_transitions(2, 1, io.StringIO())


def test_readdreamdata_reads_the_parquet_file(tmp_path, monkeypatch):
    """The DREAM reader gets the levels from the lines, and A from gA and the g of the upper level."""
    from artisatomic import readdreamdata

    datapath = tmp_path / "DREAM" / "atomic_data.parquet"
    datapath.parent.mkdir()
    pl.DataFrame(
        {
            "Z": [58, 58, 59],
            "C": [1, 1, 1],
            "Wavelength": [5000.0, 5263.0, 4000.0],
            "Lower_Level": [0.0, 1000.0, 0.0],
            "Lower_Type": ["(e)", "(e)", "(o)"],
            "Lower_J": [4.0, 3.0, 4.5],
            "Upper_Level": [20000.0, 20000.0, 25000.0],
            "Upper_Type": ["(o)", "(o)", "(e)"],
            "Upper_J": [5.0, 5.0, 5.5],
            "gA": [1.1e9, 2.2e9, 1.2e9],
            "CF": ["0.5", "n", None],
        }
    ).write_parquet(datapath)
    monkeypatch.setattr(readdreamdata, "dreamfolder", tmp_path)
    monkeypatch.setattr(readdreamdata, "dreamhdf5path", tmp_path / "DREAM.h5")
    monkeypatch.setattr(readdreamdata, "dreamdatapath", datapath)
    readdreamdata.read_dreamdata.cache_clear()
    try:
        assert readdreamdata.extend_ion_list([]) == [(58, [(2, "dream")]), (59, [(2, "dream")])]
        _, energy_levels, transitions = readdreamdata.read_levels_and_transitions(58, 2, io.StringIO())
    finally:
        readdreamdata.read_dreamdata.cache_clear()

    assert [(level.energyabovegsinpercm, level.g, level.parity) for level in energy_levels] == [
        (0.0, 9.0, 0),
        (1000.0, 7.0, 0),
        (20000.0, 11.0, 1),
    ]
    assert [(t.lowerlevel, t.upperlevel) for t in transitions] == [(0, 2), (1, 2)]
    assert [t.A for t in transitions] == pytest.approx([1.0e8, 2.0e8])


def test_converted_parquet_path_checks_the_hash_of_the_hdf5_file(tmp_path):
    """A missing Parquet file or a changed HDF5 file stops the run with the command that repairs it."""
    hdf5path = tmp_path / "data.h5"
    parquetpath = tmp_path / "data" / "table.parquet"
    with pytest.raises(FileNotFoundError, match=r"hdf5_to_parquet\.py"):
        converted_parquet_path(parquetpath, hdf5path)

    parquetpath.parent.mkdir()
    pl.DataFrame({"value": [1]}).write_parquet(
        parquetpath, metadata={"hdf5_file_sha256": hashlib.sha256(b"abc").hexdigest()}
    )
    # with no HDF5 file, as on a machine that has only the Parquet files, the function cannot check
    assert converted_parquet_path(parquetpath, hdf5path) == parquetpath
    hdf5path.write_bytes(b"abc")
    assert converted_parquet_path(parquetpath, hdf5path) == parquetpath
    # a change that keeps the size
    hdf5path.write_bytes(b"abd")
    with pytest.raises(ValueError, match=r"Convert data\.h5 again"):
        converted_parquet_path(parquetpath, hdf5path)


def test_hdf5_to_parquet_series_from_array():
    """The script gives each column a type that Parquet can hold, or it rejects the column."""
    series_from_array = hdf5_to_parquet.series_from_array

    assert series_from_array("a", np.array([b"ab", b"c"])).to_list() == ["ab", "c"]
    # bytes that are not UTF-8 stay bytes
    assert series_from_array("a", np.array([b"\xff"])).dtype == pl.Binary

    def objects(*values: object) -> np.ndarray:
        return np.array(values, dtype=object)

    # polars takes the type from the first value, and the script must not depend on the order
    assert series_from_array("a", objects(1, 2.5)).to_list() == [1.0, 2.5]
    # pandas writes NaN for a missing value of an object column
    assert series_from_array("a", objects(0.5, float("nan"), "n")).to_list() == ["0.5", None, "n"]
    assert series_from_array("a", objects(b"x", float("nan"))).to_list() == ["x", None]
    assert series_from_array("a", objects(True, False)).dtype == pl.Boolean

    with pytest.raises(hdf5_to_parquet.NoTableError):
        series_from_array("a", np.array([1 + 2j]))
    with pytest.raises(hdf5_to_parquet.NoTableError):
        hdf5_to_parquet.table_from_array(np.zeros((2, 2, 2)))


def test_hdf5_to_parquet_unpickles_only_numpy_arrays():
    """The script unpickles a numpy array of objects, and refuses a pickle that names another function.

    An unpickle calls each function that the pickle names, so a pickle in a downloaded file can run
    any code.
    """
    array = np.array([[1, "n"]], dtype=object)
    assert hdf5_to_parquet.unpickle(pickle.dumps(array)).tolist() == array.tolist()
    with pytest.raises(pickle.UnpicklingError, match=r"pathlib\.\S*Path"):
        hdf5_to_parquet.unpickle(pickle.dumps(Path("a")))

    # numpy scalar() unpickles the data of a type with Python objects without ArrayUnpickler
    floats = np.array([np.float64(1.5), "n"], dtype=object)
    assert hdf5_to_parquet.unpickle(pickle.dumps(floats)).tolist() == floats.tolist()
    with pytest.raises(pickle.UnpicklingError, match="scalar of Python objects"):
        hdf5_to_parquet.unpickle(pickle.dumps(np.zeros(1, dtype=[("a", object)])[0]))


def test_hdf5_to_parquet_checks_the_output_paths(tmp_path):
    """The script refuses an output path that it cannot write without the loss of a table."""
    with pytest.raises(ValueError, match="no extension"):
        hdf5_to_parquet.output_folder_of(tmp_path / "data")
    # macOS or Windows gives one file to two names that differ only in case, in the separator, in
    # the Unicode form (a composed and a decomposed e with an acute accent), or in a period or a
    # space at the end of a part
    for clash in [
        ["Lines.parquet", "lines.parquet"],
        ["a/b.parquet", "a\\b.parquet"],
        ["\u00e9.parquet", "e\u0301.parquet"],
        ["a/b.parquet", "a./b.parquet"],
        ["a/b.parquet", "a /b.parquet"],
        # the output file of /a is also the folder of /a.parquet/b
        ["a.parquet", "a.parquet/b.parquet"],
    ]:
        with pytest.raises(ValueError, match="one output file or folder"):
            hdf5_to_parquet.check_output_paths(tmp_path, clash)
    # Windows writes a file with the name of a device to the device
    for devicepath in ["NUL.parquet", "group/com1.parquet", "con.x/b.parquet"]:
        with pytest.raises(ValueError, match="Windows device"):
            hdf5_to_parquet.check_output_paths(tmp_path, [devicepath])
    hdf5_to_parquet.check_output_paths(tmp_path, ["a/b.parquet", "a/c.parquet", "console.parquet"])
    # Windows reads a backslash as a separator and C: as a drive
    for unsafepath in ["../lines.parquet", "..\\lines.parquet", "a\\..\\..\\lines.parquet", "C:lines.parquet"]:
        with pytest.raises(ValueError, match="outside the output folder"):
            hdf5_to_parquet.check_output_paths(tmp_path, [unsafepath])
    # Windows removes the periods and the spaces at the end of a part, so these parts become empty
    for emptypath in ["a/ /b.parquet", "a/.../b.parquet", "a//b.parquet"]:
        with pytest.raises(ValueError, match="only periods or spaces"):
            hdf5_to_parquet.check_output_paths(tmp_path, [emptypath])
    # NTFS reads table:stream as an alternate data stream of a file with the name table
    for badpath in ["table:stream.parquet", "a/b?.parquet", "a\tb.parquet"]:
        with pytest.raises(ValueError, match="a character that Windows refuses"):
            hdf5_to_parquet.check_output_paths(tmp_path, [badpath])


def write_pandas_hdfstore(path, columns, indexlevels):
    """Write a pandas HDFStore of the "fixed" format, as DataFrame.to_hdf() writes one.

    The test writes the file itself, because the DREAM line list is not part of this repository
    and pandas is not a dependency. columns maps each column name to its values, and indexlevels
    maps each index level name to its values. A name of None gives a level with no name.
    """
    h5py = pytest.importorskip("h5py")

    with h5py.File(path, "w") as h5file:
        group = h5file.create_group("atomic_data")
        group.attrs["pandas_type"] = b"frame"
        group.attrs["axis1_nlevels"] = len(indexlevels)
        group.attrs["nblocks"] = 2

        def write_pickle(name, obj):
            # pytables holds a pickled object as a variable-length array of bytes
            dataset = group.create_dataset(name, (1,), dtype=h5py.vlen_dtype(np.uint8))
            dataset[0] = np.frombuffer(pickle.dumps(obj), dtype=np.uint8)
            return dataset

        for level, (name, values) in enumerate(indexlevels):
            uniquevalues = list(dict.fromkeys(values))
            dataset = write_pickle(f"axis1_level{level}", np.array(uniquevalues, dtype=object))
            # pytables stores the pickle of None as the name of a level with no name
            dataset.attrs["name"] = b"N." if name is None else name.encode()
            group.create_dataset(
                f"axis1_label{level}", data=np.array([uniquevalues.index(v) for v in values], dtype=np.int8)
            )

        # block 0 holds the float columns, block 1 the columns of Python objects. pandas stores
        # the transpose of each block, with the rows first, and sets the attribute transposed
        names = list(columns)
        nrows = len(next(iter(columns.values())))
        floatnames = [name for name in names if all(isinstance(v, float) for v in columns[name])]
        objectnames = [name for name in names if name not in floatnames]
        group.create_dataset("block0_items", data=np.array([n.encode() for n in floatnames]))
        group.create_dataset(
            "block0_values", data=np.array([[columns[n][row] for n in floatnames] for row in range(nrows)])
        ).attrs["transposed"] = 1
        group.create_dataset("block1_items", data=np.array([n.encode() for n in objectnames]))
        write_pickle(
            "block1_values",
            np.array([[columns[n][row] for n in objectnames] for row in range(nrows)], dtype=object),
        ).attrs["transposed"] = 1
        group.create_dataset("axis0", data=np.array([n.encode() for n in names]))


def test_hdf5_to_parquet_rebuilds_a_pandas_frame(tmp_path):
    """The script rebuilds a pandas HDFStore with h5py, and needs no pandas to do it.

    The index levels come first, then the columns in the order of the frame. The script matches
    the values to the columns by name, so the two blocks can hold them in any order.
    """
    pytest.importorskip("h5py")

    path = tmp_path / "store.h5"
    write_pandas_hdfstore(
        path,
        columns={
            "Wavelength": [3175.982, 3215.81],
            "Lower_Level": [0, 1053],
            "Lower_Type": ["(e)", "(o)"],
            "Lower_J": [1.5, 2.5],
            # one column of two types becomes a String column, as CF does in the DREAM line list
            "CF": [0.047, "n"],
        },
        indexlevels=[("Z", [57, 57]), (None, [0, 1])],
    )

    assert hdf5_to_parquet.convert_file(path) == [tmp_path / "store" / "atomic_data.parquet"]
    df = pl.read_parquet(tmp_path / "store" / "atomic_data.parquet")
    # pandas calls a level with no name level_1 when it makes the level a column
    assert df.columns == ["Z", "level_1", "Wavelength", "Lower_Level", "Lower_Type", "Lower_J", "CF"]
    # a column of Python integers becomes Int64, so the polars expressions can read it
    assert df.schema["Z"] == pl.Int64
    assert df.schema["Lower_Level"] == pl.Int64
    assert df.schema["CF"] == pl.String
    assert df.rows() == [
        (57, 0, 3175.982, 0, "(e)", 1.5, "0.047"),
        (57, 1, 3215.81, 1053, "(o)", 2.5, "n"),
    ]
    metadata = pl.read_parquet_metadata(tmp_path / "store" / "atomic_data.parquet")
    # the HDF5 attributes of the group go into the metadata of the Parquet file
    assert metadata["pandas_type"] == "frame"
    assert metadata["hdf5_file"] == "store.h5"
    assert metadata["hdf5_object"] == "/atomic_data"
    assert metadata["hdf5_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_hdf5_to_parquet_rejects_two_columns_of_one_name(tmp_path):
    """An index level and a column of one name stop the run, because Parquet holds each name one time."""
    pytest.importorskip("h5py")

    path = tmp_path / "store.h5"
    write_pandas_hdfstore(path, columns={"Z": [1.0], "gA": [2.0]}, indexlevels=[("Z", [57])])
    with pytest.raises(ValueError, match="with the name Z"):
        hdf5_to_parquet.convert_file(path)


def test_hdf5_to_parquet_rejects_another_pandas_format(tmp_path):
    """A pandas group that is not a frame of the "fixed" format names the format that the script needs."""
    h5py = pytest.importorskip("h5py")

    path = tmp_path / "table.h5"
    with h5py.File(path, "w") as h5file:
        h5file.create_group("atomic_data").attrs["pandas_type"] = b"frame_table"
    with pytest.raises(ValueError, match="format='fixed'"):
        hdf5_to_parquet.convert_file(path)


def test_hdf5_to_parquet_writes_each_table(tmp_path):
    """The script writes a compound data set and a plain array as tables, and skips a scalar.

    The AOIFE file holds its tables as compound data sets in the root group. The attributes of the
    root group go into the metadata of each table, with a slash before the name.
    """
    h5py = pytest.importorskip("h5py")

    path = tmp_path / "aoife.hdf5"
    levels = np.array(
        [(2, 0, 0.0, b"He", True), (2, 1, 24.6, b"He", False)],
        dtype=[("atomic_number", "i8"), ("ion_number", "i8"), ("energy", "f8"), ("symbol", "S3"), ("metastable", "?")],
    )
    with h5py.File(path, "w") as h5file:
        h5file.attrs["md5"] = b"6df1b7429ac8df8be7a3e41a877e6338"
        h5file.create_dataset("levels_data", data=levels)
        h5file.create_dataset("group/zeta_data", data=np.array([[1.0, 2.0], [3.0, 4.0]]))
        h5file["group/zeta_data"].attrs["source"] = "a test"
        h5file["group/zeta_data"].attrs["t_rad"] = np.array([2000, 4000])
        h5file.create_dataset("scalar", data=1.0)

    assert sorted(hdf5_to_parquet.convert_file(path)) == [
        tmp_path / "aoife" / "group" / "zeta_data.parquet",
        tmp_path / "aoife" / "levels_data.parquet",
    ]
    dflevels = pl.read_parquet(tmp_path / "aoife" / "levels_data.parquet")
    assert dflevels.schema == pl.Schema(
        {
            "atomic_number": pl.Int64,
            "ion_number": pl.Int64,
            "energy": pl.Float64,
            "symbol": pl.String,
            "metastable": pl.Boolean,
        }
    )
    assert dflevels.rows() == [(2, 0, 0.0, "He", True), (2, 1, 24.6, "He", False)]
    dfzeta = pl.read_parquet(tmp_path / "aoife" / "group" / "zeta_data.parquet")
    assert dfzeta.rows() == [(1.0, 2.0), (3.0, 4.0)]
    assert dfzeta.columns == ["column_0", "column_1"]
    metadata = pl.read_parquet_metadata(tmp_path / "aoife" / "group" / "zeta_data.parquet")
    assert metadata["source"] == "a test"
    assert metadata["hdf5_object"] == "/group/zeta_data"
    assert metadata["t_rad"] == "[2000, 4000]"
    assert metadata["/md5"] == "6df1b7429ac8df8be7a3e41a877e6338"
    assert pl.read_parquet_metadata(tmp_path / "aoife" / "levels_data.parquet")["/md5"] == metadata["/md5"]

    # an attribute with the name of a key of the script stops the run, because one value would be lost
    with h5py.File(path, "a") as h5file:
        h5file["levels_data"].attrs["hdf5_file"] = "another file"
    with pytest.raises(ValueError, match="more than one metadata item with the key hdf5_file"):
        hdf5_to_parquet.convert_file(path)

    # the root attribute group/x and the attribute x of /group both become /group/x
    with h5py.File(path, "a") as h5file:
        del h5file["levels_data"].attrs["hdf5_file"]
        h5file.attrs["group/x"] = "of the root"
        h5file["group"].attrs["x"] = "of the group"
    with pytest.raises(ValueError, match="more than one metadata item with the key /group/x"):
        hdf5_to_parquet.convert_file(path)


def test_hdf5_to_parquet_replaces_the_output_folder_only_after_a_good_conversion(tmp_path, monkeypatch):
    """A conversion that fails keeps the earlier tables. A good conversion removes each table that went away."""
    h5py = pytest.importorskip("h5py")

    path = tmp_path / "data.h5"
    outputfolder = tmp_path / "data"
    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("a", data=np.array([1.0]))
        h5file.create_dataset("b", data=np.array([2.0]))
    hdf5_to_parquet.convert_file(path)

    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("a", data=np.array([3.0]))
        h5file.create_group("frame").attrs["pandas_type"] = b"frame_table"
    with pytest.raises(ValueError, match="format='fixed'"):
        hdf5_to_parquet.convert_file(path)
    assert sorted(child.name for child in outputfolder.iterdir()) == ["a.parquet", "b.parquet"]
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [1.0]

    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("a", data=np.array([3.0]))
    hdf5_to_parquet.convert_file(path)
    assert sorted(child.name for child in outputfolder.iterdir()) == ["a.parquet"]
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [3.0]

    # a failure of the last rename puts the earlier folder back
    def failing_rename(self, target):
        if self.name == "new":
            msg = "the file system refuses the rename"
            raise OSError(msg)
        return original_rename(self, target)

    original_rename = Path.rename
    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="refuses the rename"):
        hdf5_to_parquet.convert_file(path)
    monkeypatch.undo()
    assert sorted(child.name for child in tmp_path.iterdir()) == ["data", "data.h5"]
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [3.0]

    # the script deletes only the folders that it made, and not a folder of the user beside them
    (tmp_path / "data.old").mkdir()
    (tmp_path / "data.partial").mkdir()
    hdf5_to_parquet.convert_file(path)
    assert sorted(child.name for child in tmp_path.iterdir()) == ["data", "data.h5", "data.old", "data.partial"]

    # the script deletes the output folder as a whole, so it refuses a folder with a file of the
    # user, also a hidden file. It permits only the .DS_Store of the Finder of macOS
    (outputfolder / ".DS_Store").write_text("")
    hdf5_to_parquet.convert_file(path)
    for filename in ["notes.txt", ".notes"]:
        (outputfolder / filename).write_text("notes")
        with pytest.raises(FileExistsError, match=re.escape(filename)):
            hdf5_to_parquet.convert_file(path)
        (outputfolder / filename).unlink()

    # if the earlier folder cannot go back, the script keeps it and names its path
    def failing_renames(self, target):
        if self.name in {"new", "old"}:
            msg = "the file system refuses the rename"
            raise OSError(msg)
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_renames)
    with pytest.raises(RuntimeError, match="could not put back") as excinfo:
        hdf5_to_parquet.convert_file(path)
    monkeypatch.undo()
    backupfolder = Path(str(excinfo.value).removesuffix(".").rpartition(" ")[2])
    assert backupfolder.parent.name.startswith("data.partial-")
    assert pl.read_parquet(backupfolder / "a.parquet")["value"].to_list() == [3.0]


def converted_table(value: float, hdf5name: str = "data.h5") -> tuple[str, pl.DataFrame, dict[str, str]]:
    """Give the table a.parquet as convert_file() gives it to write_tables(), with the record of its HDF5 file."""
    metadata = {"hdf5_file": hdf5name, "hdf5_file_sha256": "00", "hdf5_object": "/a"}
    return ("a.parquet", pl.DataFrame({"value": [value]}), metadata)


def test_write_tables_keeps_a_parquet_file_that_the_script_did_not_write(tmp_path):
    """An unrelated Parquet file beside the converted tables must stop the conversion, and each file must stay.

    The script replaces the output folder as a whole. The extension .parquet does not show that
    the script wrote a file.
    """
    hdf5path = tmp_path / "data.h5"
    hdf5path.write_bytes(b"")
    outputfolder = tmp_path / "data"
    tables = [
        converted_table(1.0),
        (
            "group/b.parquet",
            pl.DataFrame({"value": [5.0]}),
            {"hdf5_file": "data.h5", "hdf5_file_sha256": "00", "hdf5_object": "/group/b"},
        ),
    ]
    hdf5_to_parquet.write_tables(outputfolder, tables, hdf5path)
    pl.DataFrame({"result": [42]}).write_parquet(outputfolder / "analysis.parquet")

    def contents() -> dict[str, bytes]:
        return {
            str(path.relative_to(tmp_path)): path.read_bytes() for path in sorted(tmp_path.rglob("*")) if path.is_file()
        }

    before = contents()
    with pytest.raises(
        FileExistsError, match=r"cannot identify as tables of data\.h5, for example .*analysis\.parquet"
    ):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert contents() == before

    # a file that is not a Parquet file, with the extension .parquet
    (outputfolder / "analysis.parquet").write_text("notes of the user", encoding="utf-8")
    before = contents()
    with pytest.raises(FileExistsError, match=r"analysis\.parquet"):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert contents() == before

    # with no such file, a changed source converts again, and a table that it no longer holds goes away
    (outputfolder / "analysis.parquet").unlink()
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert sorted(str(path.relative_to(outputfolder)) for path in outputfolder.rglob("*")) == ["a.parquet"]
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [2.0]


def test_write_tables_replaces_the_tables_of_an_earlier_release(tmp_path):
    """A table with the record of the same HDF5 file and a different hash is a table of the script."""
    hdf5path = tmp_path / "data.h5"
    hdf5path.write_bytes(b"")
    outputfolder = tmp_path / "data"
    outputfolder.mkdir()
    # the metadata of the first release of the script: the name and the hash of the HDF5 file
    pl.DataFrame({"value": [1.0]}).write_parquet(
        outputfolder / "old.parquet", metadata={"hdf5_file": "data.h5", "hdf5_file_sha256": "an earlier hash"}
    )
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert [path.name for path in outputfolder.iterdir()] == ["a.parquet"]


def test_write_tables_compares_the_source_name_as_the_file_system_does(tmp_path):
    """Tables of a different HDF5 file with the same output folder stay. A second spelling of one file converts."""
    outputfolder = tmp_path / "data"
    (tmp_path / "data.h5").write_bytes(b"")
    (tmp_path / "data.hdf5").write_bytes(b"")
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0, "data.hdf5")], tmp_path / "data.hdf5")
    with pytest.raises(FileExistsError, match=r"cannot identify as tables of data\.h5"):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [1.0]
    # a recorded name that is a path names no file beside the HDF5 file
    hdf5_to_parquet.write_tables(tmp_path / "other", [converted_table(1.0, "../data.h5")], tmp_path / "other.h5")
    with pytest.raises(FileExistsError, match=r"cannot identify as tables of other\.h5"):
        hdf5_to_parquet.write_tables(tmp_path / "other", [converted_table(2.0, "other.h5")], tmp_path / "other.h5")

    # Data.h5 and data.h5 are one file only on a file system that ignores the case
    upperpath = tmp_path / "Data.h5"
    onefile = upperpath.exists()
    if not onefile:
        upperpath.write_bytes(b"")
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(3.0, "data.hdf5")], tmp_path / "data.hdf5")
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(4.0, "Data.h5")], tmp_path / "data.hdf5")
    if onefile:
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(5.0)], tmp_path / "data.h5")
        assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [5.0]
    else:
        with pytest.raises(FileExistsError, match=r"cannot identify as tables of data\.h5"):
            hdf5_to_parquet.write_tables(outputfolder, [converted_table(5.0)], tmp_path / "data.h5")
        assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [4.0]


def folder_contents(folder: Path) -> dict[str, bytes]:
    """Give the bytes of each file below a folder, with the path of the file in the folder as the key."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()
    }


def test_write_tables_keeps_a_copy_of_a_table_with_a_different_name(tmp_path):
    """A copy of a table has the records of the table. Its path is not the path of the object, so it stays.

    A file that a program derives from a table can keep the metadata of the table in the same way.
    """
    import shutil

    hdf5path = tmp_path / "data.h5"
    hdf5path.write_bytes(b"")
    outputfolder = tmp_path / "data"
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0)], hdf5path)
    shutil.copyfile(outputfolder / "a.parquet", outputfolder / "backup_of_a.parquet")
    before = folder_contents(tmp_path)
    with pytest.raises(
        FileExistsError, match=r"cannot identify as tables of data\.h5, for example .*backup_of_a\.parquet"
    ):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert folder_contents(tmp_path) == before

    # filekey() compares the two paths, so a table whose name has a different case is still the table
    (outputfolder / "backup_of_a.parquet").unlink()
    (outputfolder / "a.parquet").rename(outputfolder / "A.parquet")
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], hdf5path)
    assert [path.name for path in outputfolder.iterdir()] == ["a.parquet"]


def test_write_tables_stops_for_a_table_that_it_cannot_identify(tmp_path):
    """A table with no readable record stops the conversion, and the message does not say who wrote the file."""
    outputfolder = tmp_path / "data"
    (tmp_path / "data.h5").write_bytes(b"")
    message = r"cannot identify as tables of data\.h5, for example .*a\.parquet\. Move them out of the folder"

    # the HDF5 file had the name data.hdf5 at the time of the conversion, and that name is gone
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0, "data.hdf5")], tmp_path / "data.hdf5")
    with pytest.raises(FileExistsError, match=message):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")

    # a table that a copy cut short
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0, "data.hdf5")], tmp_path / "data.hdf5")
    tablepath = outputfolder / "a.parquet"
    tablepath.write_bytes(tablepath.read_bytes()[: tablepath.stat().st_size // 2])
    with pytest.raises(FileExistsError, match=message):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")

    # a recorded name that is not a valid file name gives the same message, and no other error
    pl.DataFrame({"value": [1.0]}).write_parquet(tablepath, metadata={"hdf5_file": "a\x00b"})
    with pytest.raises(FileExistsError, match=message):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")


def test_write_tables_permits_the_appledouble_files_of_macos(tmp_path):
    """An AppleDouble file of macOS must not stop the next conversion.

    On some file systems, macOS writes ._name beside a file or a folder with extended attributes.
    A file with that name pattern that is not an AppleDouble file, or that has no file beside
    it, is a file of the user.
    """
    hdf5path = tmp_path / "data.h5"
    hdf5path.write_bytes(b"")
    outputfolder = tmp_path / "data"
    grouptable = (
        "group/b.parquet",
        pl.DataFrame({"value": [5.0]}),
        {"hdf5_file": "data.h5", "hdf5_file_sha256": "00", "hdf5_object": "/group/b"},
    )
    appledouble = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        "
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0), grouptable], hdf5path)
    for name in ("._a.parquet", "._group", "group/._b.parquet"):
        (outputfolder / name).write_bytes(appledouble)
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0), grouptable], hdf5path)
    assert sorted(folder_contents(outputfolder)) == ["a.parquet", "group/b.parquet"]
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [2.0]

    for name, content in (("._a.parquet", b"notes of the user"), ("._gone.parquet", appledouble), ("._", appledouble)):
        (outputfolder / name).write_bytes(content)
        before = folder_contents(tmp_path)
        with pytest.raises(FileExistsError, match=r"cannot identify as tables of data\.h5"):
            hdf5_to_parquet.write_tables(outputfolder, [converted_table(3.0)], hdf5path)
        assert folder_contents(tmp_path) == before
        (outputfolder / name).unlink()


def test_hdf5_to_parquet_keeps_the_backup_when_the_output_folder_reappears(tmp_path, monkeypatch):
    """Another process can make the output folder between the two renames. The backup must stay.

    The output folder that exists then is not the new tables, so the backup is the only copy of
    the earlier tables.
    """
    outputfolder = tmp_path / "data"
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0)], tmp_path / "data.h5")
    original_rename = Path.rename

    def rename_after_another_process(self, target):
        if self.name == "new":
            outputfolder.mkdir()
            msg = "the output folder exists"
            raise OSError(msg)
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_after_another_process)
    with pytest.raises(RuntimeError, match="could not put back") as excinfo:
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")
    monkeypatch.undo()
    backupfolder = Path(str(excinfo.value).removesuffix(".").rpartition(" ")[2])
    assert pl.read_parquet(backupfolder / "a.parquet")["value"].to_list() == [1.0]


def test_hdf5_to_parquet_finishes_when_an_interrupt_follows_the_last_rename(tmp_path, monkeypatch):
    """An interrupt after the last rename finds the new tables in their place, so the backup goes away."""
    outputfolder = tmp_path / "data"
    hdf5_to_parquet.write_tables(outputfolder, [converted_table(1.0)], tmp_path / "data.h5")
    original_rename = Path.rename

    def rename_then_interrupt(self, target):
        result = original_rename(self, target)
        if self.name == "new":
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "rename", rename_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        hdf5_to_parquet.write_tables(outputfolder, [converted_table(2.0)], tmp_path / "data.h5")
    monkeypatch.undo()
    assert pl.read_parquet(outputfolder / "a.parquet")["value"].to_list() == [2.0]
    assert [child.name for child in tmp_path.iterdir()] == ["data"]


def test_hdf5_to_parquet_refuses_a_file_at_the_output_folder_path(tmp_path):
    """The output folder of data.parquet.h5 is data.parquet. The script keeps a file of that name."""
    outputfolder = tmp_path / "data.parquet"
    outputfolder.write_text("a table of the user")
    with pytest.raises(FileExistsError, match="not a folder"):
        hdf5_to_parquet.write_tables(outputfolder, [], tmp_path / "data.h5")
    assert outputfolder.read_text() == "a table of the user"
    assert [child.name for child in tmp_path.iterdir()] == ["data.parquet"]

    # a symbolic link in the output folder, also with the extension .parquet, is not a file of the script
    outputfolder = tmp_path / "data"
    outputfolder.mkdir()
    (outputfolder / "table.parquet").symlink_to(tmp_path / "data.parquet")
    with pytest.raises(FileExistsError, match=r"table\.parquet"):
        hdf5_to_parquet.write_tables(outputfolder, [], tmp_path / "data.h5")
    assert (outputfolder / "table.parquet").is_symlink()


def test_hdf5_to_parquet_refuses_two_files_with_one_output_folder(tmp_path, monkeypatch):
    """The second conversion would delete the tables of the first, so the script converts neither file."""
    # macOS gives one folder to a composed and a decomposed e with an acute accent
    # a file in the output folder of another file: the first conversion would delete it
    for names in [("data.h5", "data.hdf5"), ("\u00e9.h5", "e\u0301.hdf5"), ("data.h5", "data/source.parquet")]:
        monkeypatch.setattr("sys.argv", ["hdf5_to_parquet.py", *(str(tmp_path / name) for name in names)])
        with pytest.raises(SystemExit):
            hdf5_to_parquet.main()


def test_hdf5_to_parquet_writes_an_empty_folder_for_a_file_with_no_table(tmp_path):
    """A table that went away from the HDF5 file also goes away from the output folder."""
    h5py = pytest.importorskip("h5py")

    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("a", data=np.array([1.0]))
    hdf5_to_parquet.convert_file(path)
    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("scalar", data=1.0)
    assert hdf5_to_parquet.convert_file(path) == []
    assert list((tmp_path / "data").iterdir()) == []


def test_hdf5_to_parquet_output_goes_to_the_boyle_reader(aoife_folder):
    """The boyle reader reads the tables that the script writes, and it stops after a change to the HDF5 file."""
    h5py = pytest.importorskip("h5py")
    from artisatomic import readboyledata

    hdf5path = aoife_folder.parent / "aoife.hdf5"
    with h5py.File(hdf5path, "w") as h5file:
        for name, table in aoife_tables().items():
            h5file.create_dataset(name, data=table.to_numpy(structured=True))
    hdf5_to_parquet.convert_file(hdf5path)

    ionization_energy_in_ev, energy_levels, transitions = readboyledata.read_levels_and_transitions(2, 1, io.StringIO())
    assert ionization_energy_in_ev == 24.587
    assert len(energy_levels) == 3
    assert transitions.height == 2

    readboyledata.read_aoife_table.cache_clear()
    with hdf5path.open("ab") as h5file:
        h5file.write(b"\0")
    with pytest.raises(ValueError, match=r"Convert aoife\.hdf5 again"):
        readboyledata.read_levels_and_transitions(2, 1, io.StringIO())


def test_readlisbondata_reads_the_levels_and_lines_csv(tmp_path):
    """The reader reads the two CSV files of one ion, past the eight lines of provenance.

    The reader derives J from g, keeps the file index of every level, and keeps the wavelength
    in Angstrom for the gf-to-A constant.
    """
    from artisatomic import readlisbondata

    (tmp_path / "levels.csv").write_text(
        lisbon_provenance("Number Levels", 2) + ",Energy[cm^-1],g,RelConfig\n0,0.0,1,4f(2)0\n1,1000.0,5,4f(2)4\n"
    )
    (tmp_path / "lines.csv").write_text(
        lisbon_provenance("Number Transitions", 1) + ",Lower,Upper,gf,Wavelength[Ang]\n0,0,1,0.25,10000.0\n"
    )

    dflevels = readlisbondata.read_levels_csv(tmp_path / "levels.csv")
    dflines = readlisbondata.read_lines_csv(tmp_path / "lines.csv")

    assert dflevels.select("fileindex", "energy", "j", "label").rows() == [
        (0, 0.0, 0.0, "4f(2)0"),
        (1, 1000.0, 2.0, "4f(2)4"),
    ]
    assert dflines.select("level_index_lower", "level_index_upper", "gf", "wavelength").rows() == [
        (0, 1, 0.25, 10000.0)
    ]

    # the levels are already in energy order here, so every level keeps its file index
    energy_levels, levelid_of_fileindex = readlisbondata.read_levels_data(dflevels)
    assert levelid_of_fileindex == {0: 0, 1: 1}
    assert [level.levelname for level in energy_levels] == ["4f(2)0, j=0.0, index=0", "4f(2)4, j=2.0, index=1"]
    assert [level.g for level in energy_levels] == [1.0, 5.0]

    transitions = readlisbondata.read_lines_data(energy_levels, dflines, levelid_of_fileindex)
    assert transitions.select("lowerlevel", "upperlevel").rows() == [(0, 1)]
    # the same bits as the Python formula
    assert transitions["A"].to_list() == [0.25 / (gf_to_a_coefficient * 5.0 * 10000.0**2)]


def test_resolve_transition_levelid_columns():
    """The function maps each file index to its level id, puts the lower id first, and names the first bad row."""
    levelid_of_fileindex = {10: 0, 20: 1, 30: 2}
    dflines = pl.DataFrame({"lo": [30, 10, 20], "up": [10, 20, 30]})
    result = resolve_transition_levelid_columns(dflines, "lo", "up", levelid_of_fileindex, "the test file")
    assert result.rows() == [(0, 2), (0, 1), (1, 2)]
    assert result.schema == pl.Schema({"lowerlevel": pl.Int64, "upperlevel": pl.Int64})

    dfunknown = pl.DataFrame({"lo": [10, 99, 20], "up": [20, 30, 40]})
    with pytest.raises(ValueError, match="Transition 99 -> 30 in the test file names file index 99"):
        resolve_transition_levelid_columns(dfunknown, "lo", "up", levelid_of_fileindex, "the test file")

    dfunknownupper = pl.DataFrame({"lo": [10, 20], "up": [20, 40]})
    with pytest.raises(ValueError, match="Transition 20 -> 40 in the test file names file index 40"):
        resolve_transition_levelid_columns(dfunknownupper, "lo", "up", levelid_of_fileindex, "the test file")

    # a cast would cut 20.5 to 20, and the transition would go to a wrong level
    dffloat = pl.DataFrame({"lo": [10.0, 20.5], "up": [20.0, 30.0]})
    with pytest.raises(ValueError, match="The test file gives the file indices of the column lo as Float64 values"):
        resolve_transition_levelid_columns(dffloat, "lo", "up", levelid_of_fileindex, "the test file")

    dfsamelevel = pl.DataFrame({"lo": [10, 20], "up": [20, 20]})
    with pytest.raises(ValueError, match="Transition 20 -> 20 in the test file names the same level two times"):
        resolve_transition_levelid_columns(dfsamelevel, "lo", "up", levelid_of_fileindex, "the test file")


def test_readlisbondata_maps_file_indices_to_energy_sorted_ids():
    """Lisbon lines name their levels by position in the levels file, which the reader re-sorts by energy.

    An index into the sorted list with the file's own position attaches every transition to the
    wrong pair of levels. That happens whenever the source CSV is not already in energy order. The
    map that read_levels_data() returns (as in readfacdata) prevents it. Row position keys the
    map, which matches the way the transitions file names its levels.
    """
    from artisatomic import readlisbondata

    # deliberately not in energy order: file index 0 is the HIGHEST level, 2 the ground state
    dflevels = pl.DataFrame(
        {
            "fileindex": [0, 1, 2],
            "energy": [5000.0, 1000.0, 0.0],
            "j": [2.0, 1.0, 0.0],
            "label": ["top", "mid", "gs"],
        }
    )

    energy_levels, levelid_of_fileindex = readlisbondata.read_levels_data(dflevels)

    # levels come back in ascending energy, so the file's order is exactly reversed
    assert [level.energyabovegsinpercm for level in energy_levels] == [0.0, 1000.0, 5000.0]
    assert levelid_of_fileindex == {2: 0, 1: 1, 0: 2}
    # a null parity never matches another, so the Laporte rule cannot fire...
    assert all(level.parity is None for level in energy_levels)
    # ...and J is what the delta J rule has to go on, so it must reach the level tuple
    assert [level.j for level in energy_levels] == [0.0, 1.0, 2.0]

    # one line from the file's level 2 (the ground state) to its level 0 (the top level). The second
    # row is the same line with the file's labels in the reverse order
    dflines = pl.DataFrame(
        {
            "level_index_lower": [2, 0],
            "level_index_upper": [0, 2],
            "gf": [1.0, 1.0],
            "wavelength": [2000.0, 2000.0],
        }
    )
    transitions = readlisbondata.read_lines_data(energy_levels, dflines, levelid_of_fileindex)

    # ...which is level id 0 -> 2 after the sort, written with the lower id first, both times
    assert transitions.select("lowerlevel", "upperlevel").rows() == [(0, 2), (0, 2)]
    # A uses the g of the level that ended up as the upper one (J=2, g=5), whichever the file
    # called "Upper"
    expected_a = 1.0 / (gf_to_a_coefficient * 5.0 * 2000.0**2)
    assert transitions["A"].to_list() == [expected_a, expected_a]
    assert transition_count_of_level(transitions, len(energy_levels)) == [2, 0, 2]
    # the names carry the file index, so two levels with one label and J stay apart
    assert [level.levelname for level in energy_levels] == [
        "gs, j=0.0, index=2",
        "mid, j=1.0, index=1",
        "top, j=2.0, index=0",
    ]

    # a line that names a level the table does not have means that the two files disagree about
    # the numbering. To skip it would drop every transition and write a silently empty ion.
    dflines_unknown = pl.DataFrame(
        {"level_index_lower": [2], "level_index_upper": [99], "gf": [1.0], "wavelength": [2000.0]}
    )
    with pytest.raises(ValueError, match="names file index 99"):
        readlisbondata.read_lines_data(energy_levels, dflines_unknown, levelid_of_fileindex)

    # A has no finite value for a zero wavelength, and a NaN gf gives a NaN A. The message gives
    # the file indices of the line, not the level ids.
    for gf, wavelength in ((1.0, 0.0), (float("nan"), 2000.0), (1.0, float("inf"))):
        dflines_bad = pl.DataFrame(
            {"level_index_lower": [2], "level_index_upper": [0], "gf": [gf], "wavelength": [wavelength]}
        )
        with pytest.raises(ValueError, match="Transition 2 -> 0 in the Lisbon transitions file gives no finite A"):
            readlisbondata.read_lines_data(energy_levels, dflines_bad, levelid_of_fileindex)

    dflines_nogf = pl.DataFrame(
        {"level_index_lower": [2], "level_index_upper": [0], "gf": [None], "wavelength": [2000.0]},
        schema_overrides={"gf": pl.Float64},
    )
    with pytest.raises(ValueError, match="gf"):
        readlisbondata.read_lines_data(energy_levels, dflines_nogf, levelid_of_fileindex)


def lisbon_provenance(countkey: str, rowcount: int) -> str:
    """Return the eight provenance lines of a Lisbon CSV, with the row count that its header gives.

    The real files carry "Number Levels: N" in a levels file and "Number Transitions: N" in a
    transitions file, on the seventh of the eight lines. The reader checks the count. The lines
    above it differ between the two file types, and the reader reads none of them.
    """
    islevels = countkey == "Number Levels"
    lines = [
        f"                {'Levels' if islevels else 'Transitons'} NdIII                 ",
        "*" * 71,
        "Last updated: 2021-06-13 ",
        *([] if islevels else ["Multipole:-1  #negative values for electic transtions, positive for magnetic"]),
        "Z: 60",
        "Ionization Stage: 2",
        *(["Ground State Energy[eV]: -261525.855"] if islevels else []),
        f"{countkey}: {rowcount}",
        "*" * 71,
    ]
    return "\n".join(lines) + "\n"


def write_lisbon_fixture(tmp_path, energies_percm):
    """Write the levels and transitions CSV of Nd III, with the given level energies in cm^-1.

    Every level gets g = 3, and every pair of adjacent levels gets one line. The eight rows of
    provenance text match the real files.
    """
    iondir = tmp_path / "Nd" / "NdIII"
    iondir.mkdir(parents=True)
    levelrows = "".join(f"{i},4f4,4f-3(9){i},3,0.0,{energy}\n" for i, energy in enumerate(energies_percm))
    (iondir / "NdIII_Levels.csv").write_text(
        lisbon_provenance("Number Levels", len(energies_percm))
        + ",Config,RelConfig,g,Energy[eV],Energy[cm^-1]\n"
        + levelrows
    )

    linerows = "".join(f"{i + 1},{i},0.1,800.0,12500.0,0.5,1.0\n" for i in range(len(energies_percm) - 1))
    (iondir / "NdIII_Transitions.csv").write_text(
        lisbon_provenance("Number Transitions", len(energies_percm) - 1)
        + "Upper,Lower,DeltaE[eV],DeltaE[cm^-1],Wavelength[Ang],gf,TR_rate[1/s]\n"
        + linerows
    )


def test_readlisbondata_drops_the_levels_above_the_ionisation_energy(tmp_path, monkeypatch):
    """The reader drops a level above the NIST ionisation energy, as the FAC reader does.

    A level above the ionisation energy is not a bound level of the ion. The level ids stay
    contiguous after the drop, and every line that names a dropped level goes with it.
    """
    from artisatomic import readlisbondata

    # Nd III ionises at 22.09 eV, which is 178168 cm^-1. The last two levels are above it
    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0, 200000.0, 300000.0])
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    flog = io.StringIO()
    ionization_energy_in_ev, energy_levels, transitions = readlisbondata.read_levels_and_transitions(60, 3, flog)

    assert ionization_energy_in_ev == 22.09
    assert [level.energyabovegsinpercm for level in energy_levels] == [0.0, 1000.0, 2000.0]
    # the level ids are contiguous, and each name still carries the level's own file index
    assert [level.levelname for level in energy_levels] == [
        "4f-3(9)0, j=1.0, index=0",
        "4f-3(9)1, j=1.0, index=1",
        "4f-3(9)2, j=1.0, index=2",
    ]
    # the four lines are 0-1, 1-2, 2-3 and 3-4. The last two name a dropped level
    assert transitions.select("lowerlevel", "upperlevel").rows() == [(0, 1), (1, 2)]
    assert "The reader dropped 2 levels above the ionisation energy." in flog.getvalue()
    assert "skipped 2 transitions" in flog.getvalue()


def test_readlisbondata_keeps_a_level_at_the_ionisation_energy(tmp_path, monkeypatch):
    """The drop takes a level ABOVE the ionisation energy, so a level at that energy stays.

    The FAC reader uses the same strict comparison. A level at the ionisation energy is the
    series limit, and it still has an energy that adata.txt can hold.
    """
    from artisatomic import readlisbondata
    from artisatomic.base import hc_in_ev_cm

    # Nd III ionises at 22.09 eV. The second level sits exactly there, the third just above it
    at_ionization = 22.09 / hc_in_ev_cm
    write_lisbon_fixture(tmp_path, [0.0, at_ionization, at_ionization * 1.001])
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    _, energy_levels, _ = readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())

    assert [level.energyabovegsinpercm for level in energy_levels] == [0.0, at_ionization]


def test_readlisbondata_stops_on_an_ion_whose_levels_are_all_above_the_ionisation_energy(tmp_path, monkeypatch):
    """An ion with no bound level stops the run, as an ion with no level in the file does.

    The guard on the file itself runs before the drop, so it cannot see this case. Such an ion
    would go to the output with no level and no line.
    """
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [200000.0, 300000.0])
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match="Every one of the 2 levels"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


@pytest.mark.parametrize(("row", "column"), [("1,4f4,4f-3(9)1,3,0.0,", "energy"), ("1,4f4,4f-3(9)1,,0.0,1000.0", "g")])
def test_readlisbondata_stops_on_a_level_with_a_blank_field(tmp_path, monkeypatch, row, column):
    """A level with a blank energy or a blank g stops the run, and the message names the levels file.

    The drop of the levels above the ionisation energy keeps such a level, because a null
    comparison is null. The check runs before the drop, so it sees every level of the file.
    """
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    levelsfile = tmp_path / "Nd" / "NdIII" / "NdIII_Levels.csv"
    levelstext = levelsfile.read_text(encoding="utf-8")
    levelsfile.write_text(levelstext.replace("1,4f4,4f-3(9)1,3,0.0,1000.0", row), encoding="utf-8")
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match=f"The Lisbon levels file has rows with no value: {{'{column}': 1}}"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


@pytest.mark.parametrize("extension", [".gz", ".zst", ".xz"])
def test_readlisbondata_reads_a_compressed_csv(tmp_path, monkeypatch, extension):
    """The reader finds a compressed levels or transitions CSV, as every other reader does.

    The setup scripts of the other data sets compress their files. polars reads the gzip and the
    zstd form itself. It cannot read the xz form, which the reader decompresses into memory.
    """
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    iondir = tmp_path / "Nd" / "NdIII"
    for csvfile in (iondir / "NdIII_Levels.csv", iondir / "NdIII_Transitions.csv"):
        with xopen(f"{csvfile}{extension}", mode="wt", encoding="utf-8") as fout:
            fout.write(csvfile.read_text(encoding="utf-8"))
        csvfile.unlink()
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    _, energy_levels, transitions = readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())

    assert [level.energyabovegsinpercm for level in energy_levels] == [0.0, 1000.0, 2000.0]
    assert transitions.select("lowerlevel", "upperlevel").rows() == [(0, 1), (1, 2)]


def test_readlisbondata_stops_on_a_transition_with_a_blank_level_index(tmp_path, monkeypatch):
    """A line with a blank level index stops the run, and the message names the column.

    is_in() gives null for a null index. The filter that drops the transitions of a dropped level
    would drop such a line and count it with the transitions above the ionisation energy.
    """
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    linesfile = tmp_path / "Nd" / "NdIII" / "NdIII_Transitions.csv"
    linesfile.write_text(linesfile.read_text(encoding="utf-8").replace("1,0,0.1", "1,,0.1"), encoding="utf-8")
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match="level_index_lower"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


def test_readlisbondata_stops_on_a_level_index_that_is_not_an_integer(tmp_path, monkeypatch):
    """The reader reads the file indices as integers, and the message names the file and the value."""
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    linesfile = tmp_path / "Nd" / "NdIII" / "NdIII_Transitions.csv"
    linesfile.write_text(linesfile.read_text(encoding="utf-8").replace("1,0,0.1", "1.5,0,0.1"), encoding="utf-8")
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match=r"artisatomic cannot read .*NdIII_Transitions\.csv: could not parse `1\.5`"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


def test_readlisbondata_names_a_file_that_stops_after_its_provenance_lines(tmp_path, monkeypatch):
    """A copy of a shared-drive file can stop early. polars then gives an error that names no file."""
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    linesfile = tmp_path / "Nd" / "NdIII" / "NdIII_Transitions.csv"
    linesfile.write_text("".join(linesfile.read_text(encoding="utf-8").splitlines(keepends=True)[:8]), encoding="utf-8")
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match=r"artisatomic cannot read .*NdIII_Transitions\.csv: empty CSV"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


def test_readlisbondata_stops_on_a_file_with_a_different_count_of_rows_than_its_header_declares(tmp_path, monkeypatch):
    """The Lisbon header declares the row count, as the FAC header does.

    A copy of a shared-drive file can stop between two rows. The short file then parses without
    an error, and the ion goes to the output with a part of its transitions.
    """
    from artisatomic import readlisbondata

    write_lisbon_fixture(tmp_path, [0.0, 1000.0, 2000.0])
    linesfile = tmp_path / "Nd" / "NdIII" / "NdIII_Transitions.csv"
    # drop the last row, which leaves one row under the declared count of two
    linesfile.write_text(linesfile.read_text(encoding="utf-8").rsplit("\n", maxsplit=2)[0] + "\n", encoding="utf-8")
    monkeypatch.setenv("ARTISATOMIC_LISBON_PATH", str(tmp_path))

    with pytest.raises(ValueError, match=r"= 2 but holds 1 rows\. The file is incomplete"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())

    text = linesfile.read_text(encoding="utf-8")
    linesfile.write_text(text + text.splitlines()[-1] + "\n" + text.splitlines()[-1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"= 2 but holds 3 rows\. The file has too many rows"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())

    # a header with no count at all means that the file stopped inside its own header
    linesfile.write_text(
        linesfile.read_text(encoding="utf-8").replace("Number Transitions:", "Number Somethings:"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no Number Transitions line"):
        readlisbondata.read_levels_and_transitions(60, 3, io.StringIO())


def test_readlisbondata_stops_on_an_ion_that_the_data_set_does_not_hold():
    """The reader knows the file layout of Nd and U, ion stages 2 and 3, and of no other ion.

    An assert would vanish under python -O, and a wrong element would then give a file-not-found
    error that names a path instead of the ion.
    """
    from artisatomic import readlisbondata

    with pytest.raises(ValueError, match="Nd and U only"):
        readlisbondata.read_levels_and_transitions(26, 2, io.StringIO())

    with pytest.raises(ValueError, match="ion stages 2 and 3 only"):
        readlisbondata.read_levels_and_transitions(60, 4, io.StringIO())


def test_add_handlers_if_not_set():
    """add_handlers_if_not_set() returns a new list and never overrides an ion that is already present."""
    ion_handlers: list[tuple[int, list[tuple[int, str]]]] = [(26, [(1, "cmfgen"), (2, "cmfgen")])]
    unchanged = [(26, [(1, "cmfgen"), (2, "cmfgen")])]

    result = add_handlers_if_not_set(ion_handlers, [(58, 1)], "dream")
    assert result == [(26, [(1, "cmfgen"), (2, "cmfgen")]), (58, [(1, "dream")])]

    result = add_handlers_if_not_set(ion_handlers, [(26, 3)], "dream")
    assert result == [(26, [(1, "cmfgen"), (2, "cmfgen"), (3, "dream")])]

    # an ion stage that is already present keeps its handler, whatever the new one says
    result = add_handlers_if_not_set(ion_handlers, [(26, 2)], "dream")
    assert result == unchanged

    # each call returns a new list, so none of them changed the input list
    assert ion_handlers == unchanged

    # the caller can give the ion stages as tuples or as lists (e.g. directly from json.load())
    # json.load() gives the type Any, so the lists reach the function with no type error
    ion_handlers_json: t.Any = [(26, [[1, "cmfgen"]])]
    result = add_handlers_if_not_set(ion_handlers_json, [(26, 1)], "dream")
    assert result == [(26, [[1, "cmfgen"]])]


def test_parse_ion_handlers():
    """The JSON form becomes tuples, and the parser rejects an ion that names no handler."""
    from artisatomic.ionhandlers import parse_ion_handlers

    # json.load() gives nested lists; every ion must come back as an (ion_stage, handler) tuple
    assert parse_ion_handlers([[26, [[1, "cmfgen"], [2, "cmfgen"]]]]) == [(26, [(1, "cmfgen"), (2, "cmfgen")])]

    # a bare ion stage is a leftover from when the handler was optional. The parser must name it as
    # such here. A later failure would mention neither the element nor the file.
    with pytest.raises(TypeError, match=r"Z=26 ion stage 2 .* names no handler"):
        parse_ion_handlers([[26, [[1, "cmfgen"], 2]]])


def test_keep_ions_within_limits():
    """A limit keeps an ion out of the list, and every element in the list keeps one ion or more."""
    from artisatomic.ionhandlers import keep_ions_within_limits

    ion_handlers = [(26, [(1, "cmfgen"), (2, "cmfgen"), (4, "cmfgen")]), (38, [(2, "kurucz")])]

    assert keep_ions_within_limits(ion_handlers, 2, 3, 30) == [(26, [(2, "cmfgen")])]
    assert keep_ions_within_limits(ion_handlers, 5, 6, None) == []
    assert keep_ions_within_limits(ion_handlers, None, None, None) == ion_handlers


def test_process_exists_sends_no_signal_on_windows(monkeypatch):
    """On Windows, os.kill() does not test a process, so the function must not call it."""
    from artisatomic import cli

    def fail_kill(_pid, _signum):
        msg = "os.kill() must not run on Windows"
        raise AssertionError(msg)

    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli.os, "kill", fail_kill)
    assert cli.process_exists(123456)


def test_read_csv_columns_stops_for_an_empty_field(tmp_path, monkeypatch):
    """An empty field reads as a null, and all() ignores a null unless the check fills it."""
    with zipfile.ZipFile(tmp_path / "archive.zip", "w") as ziparchive:
        ziparchive.writestr("member.csv", "1.0,2.0\n,3.0\n")
    monkeypatch.setattr(readmonsdata, "datafilepath", tmp_path)
    with pytest.raises(ValueError, match="not a finite number, or an empty value"):
        readmonsdata.read_csv_columns("archive.zip", "member.csv", 2)


def test_ion_limits_with_an_input_file_stop_the_run(tmp_path, monkeypatch, capsys):
    """An ion handlers file selects the ions, so a limit with that file is an error and not a filter."""
    from artisatomic.cli import main
    from artisatomic.ionhandlers import get_ion_handlers

    monkeypatch.chdir(tmp_path)
    # a contiguous selection, so a guard that stops working fails here and not in a later check
    ions = [[ion_stage, "cmfgen"] for ion_stage in range(1, 7)]
    (tmp_path / "artisatomicionhandlers.json").write_text(json.dumps([[8, ions]]), encoding="utf-8")

    # the file keeps ion stage 6, which the -maxionstage of the call excludes
    assert get_ion_handlers(1, 5, 8) == [(8, [(ion_stage, "cmfgen") for ion_stage in range(1, 7)])]

    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-maxionstage", "3", "-maxatomicnumber", "30"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert "remove -maxionstage, -maxatomicnumber." in capsys.readouterr().err

    # a limit that holds the value of its default is still a limit that the command line gave
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-maxionstage", "5"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert "remove -maxionstage." in capsys.readouterr().err


def test_parent_elevel_zero_normalisation_is_anchored():
    """Only a parent level that IS 0.0 may become 0, not one that only contains it.

    An earlier str.replace("0.0", "0") matched anywhere in the value. So it also rewrote "10.05"
    to "105" and "100.0" to "100". Those levels then went into the wrong group_by bucket in
    download_gammaspec_betaminus_alpha. The test calls the script's own expression.
    """
    from artisatomic.download_gammaspec_betaminus_alpha import normalise_parent_elevel

    parent_elevels = ["0.0", "0", "10.05", "100.0", "1234.5", "0.05", "0.00", "", "x"]
    normalised = (
        pl.DataFrame({"parent_elevel": parent_elevels})
        .with_columns(normalise_parent_elevel())["parent_elevel"]
        .to_list()
    )

    # the ground state, in every spelling, collapses to one group; nothing else moves
    assert normalised == ["0", "0", "10.05", "100.0", "1234.5", "0.05", "0", "", "x"]


def test_parallel_map_rejects_iterables_of_different_lengths():
    """parallel_map() refuses a short iterable, whichever path the call would otherwise have taken."""
    from artisatomic.base import parallel_map

    # Executor.map() stops at the shortest iterable, while the serial shortcut's
    # zip(strict=True) raises. The check therefore has to happen before the choice of the path. 4 items
    # take the shortcut and 40 the pool, and neither may silently do less work than the caller asked for.
    for nitems in (4, 40):
        with pytest.raises(ValueError, match=r"different lengths"):
            parallel_map(operator.sub, range(nitems), range(nitems - 1))


def test_parallel_map_matches_serial_results_on_both_sides_of_the_cutoff():
    """Both paths apply fn to one item of each iterable, in the input order."""
    from artisatomic.base import parallel_map

    # 4 items takes the serial shortcut, 40 goes to the pool. Subtraction does not commute, so
    # the results also show which iterable reaches which parameter.
    for nitems in (4, 40):
        minuends = list(range(nitems))
        subtrahends = list(range(100, 100 + nitems))
        expected = [minuend - subtrahend for minuend, subtrahend in zip(minuends, subtrahends, strict=True)]

        assert parallel_map(operator.sub, minuends, subtrahends) == expected

    # a generator yields only once and has no length, so it must survive the conversion to a list
    assert parallel_map(operator.sub, (i for i in range(4)), [1] * 4) == [-1, 0, 1, 2]


def test_split_element_ionstage_str():
    """'FeII' splits into element and ion stage, including the symbols made only of Roman numeral letters."""
    from artisatomic.base import split_element_ionstage_str

    assert split_element_ionstage_str("FeII") == (26, 2)
    assert split_element_ionstage_str("DyIII") == (66, 3)
    assert split_element_ionstage_str("SiI") == (14, 1)
    assert split_element_ionstage_str("HI") == (1, 1)

    # rstrip("IVX") would leave nothing for the elements whose symbols consist of those letters,
    # so these are the cases that used to raise ValueError
    assert split_element_ionstage_str("VI") == (23, 1)  # vanadium I, not "V" as a numeral
    assert split_element_ionstage_str("VIII") == (23, 3)  # vanadium III
    assert split_element_ionstage_str("IV") == (53, 5)  # iodine V
    assert split_element_ionstage_str("II") == (53, 1)  # iodine I
    assert split_element_ionstage_str("XeIV") == (54, 4)

    with pytest.raises(ValueError, match="Could not split"):
        split_element_ionstage_str("NotAnIon")


def test_hillier_ions_data_matches_the_cmfgen_corpus():
    """ions_data holds one entry for every CMFGEN ion, with the phot file names of that ion.

    The ion stages come from ranges, so a wrong bound drops an ion without a syntax error.
    extend_ion_list() then never offers that ion, and the checksum tests do not find the
    mistake. The two CMFGEN sets read 31 of the 199 ions. This test checks the full list.
    """
    expected_ion_stages = {
        1: [1, 2],  # H
        2: [1, 2, 3],  # He
        6: [1, 2, 3, 4, 5, 6],  # C
        7: [1, 2, 3, 4, 5, 6, 7],  # N
        8: [1, 2, 3, 4, 5, 6, 7, 8],  # O
        9: [2, 3],  # F
        10: [1, 2, 3, 4, 5, 6, 7, 8],  # Ne
        11: [1, 2, 3, 4, 5, 6, 7, 8, 9],  # Na
        12: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # Mg
        13: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # Al
        14: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],  # Si
        15: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # P
        16: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # S
        17: [4, 5, 6, 7],  # Cl
        18: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # Ar
        19: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # K
        20: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # Ca
        21: [1, 2, 3],  # Sc
        22: [2, 3],  # Ti
        24: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],  # Cr
        25: [2, 3, 4, 5, 6, 7],  # Mn
        26: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],  # Fe
        27: [1, 2, 3, 4, 5, 6, 7, 8, 9],  # Co
        28: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],  # Ni
    }
    ion_stages = {
        atomic_number: sorted(
            stage for (found_atomic_number, stage) in readhillierdata.ions_data if found_atomic_number == atomic_number
        )
        for atomic_number in sorted({atomic_number for atomic_number, _ in readhillierdata.ions_data})
    }
    assert ion_stages == expected_ion_stages

    # every ion whose phot files are not the single default file. H II and He III are bare top
    # ions, so they have no files at all.
    expected_photfilenames = {
        (1, 1): ("hiphot.dat",),
        (1, 2): (),
        (2, 1): ("heiphot_a7.dat",),
        (2, 2): ("he2phot.dat",),
        (2, 3): (),
        (6, 2): ("phot_data_A", "phot_data_B"),
        (6, 3): ("phot_data_A", "phot_data_B"),
        (7, 1): ("phot_data_A", "phot_data_B", "phot_data_C", "phot_data_D"),
        (7, 2): ("phot_data_A", "phot_data_B"),
        (7, 3): ("phot_data_A", "phot_data_B"),
        (7, 4): ("phot_data_A", "phot_data_B"),
        (8, 1): ("phot_data_A", "phot_data_B"),
        (8, 4): ("phot_data_A", "phot_data_B"),
        (9, 2): ("phot_data_a", "phot_data_b", "phot_data_c"),
        (9, 3): ("phot_data_a", "phot_data_b", "phot_data_c", "phot_data_d"),
        (14, 2): ("phot_data_A", "phot_data_B"),
        (15, 4): ("phot_data_A", "phot_data_B"),
    }
    assert {
        ion: ionfiles.photfilenames
        for ion, ionfiles in readhillierdata.ions_data.items()
        if ionfiles.photfilenames != ("phot_data_A",)
    } == expected_photfilenames


def test_hillier_extend_ion_list():
    """The CMFGEN ion list names the cmfgen handler, and it holds hydrogen."""
    result = readhillierdata.extend_ion_list([])
    assert any(atomic_number == 1 for atomic_number, _ in result)
    assert all(handler == "cmfgen" for _, listions in result for _, handler in listions)
    assert {(2, 1), (26, 1)} <= {(atomic_number, ion_stage) for atomic_number, l in result for ion_stage, _ in l}


def test_combine_phixs_routes():
    """The level's table is the sum of the kept routes, and the fractions are the shares of the sums."""
    strong = np.array([4.0, 2.0, 1.0])
    weak = np.array([1.0, 1.0, 1.0])
    faint = np.array([0.05, 0.0, 0.0])
    closed = np.zeros(3)
    combined = combine_phixs_routes([("a", strong), ("b", weak), ("c", faint), ("d", closed)], fractioncut=0.01)
    assert combined.factors == [("a", 7.0), ("b", 3.0), ("c", 0.05)]
    assert [target for target, _ in combined.fractions] == ["a", "b"]
    assert [fraction for _, fraction in combined.fractions] == pytest.approx([0.7, 0.3])
    assert combined.dropped == [("c", 0.05)]
    np.testing.assert_array_equal(combined.table, strong + weak)
    # the input tables stay as they were
    np.testing.assert_array_equal(strong, [4.0, 2.0, 1.0])

    # The weaker route has exactly 2% of the total.
    combined = combine_phixs_routes([("a", np.array([98.0])), ("b", np.array([2.0]))])
    assert combined.fractions == [("a", 1.0)]
    assert combined.dropped == [("b", 2.0)]
    np.testing.assert_array_equal(combined.table, [98.0])

    # All 50 targets have exactly 2% of the total.
    combined = combine_phixs_routes([(target, weak) for target in range(50)])
    assert combined.fractions == [(target, 0.02) for target in range(50)]
    assert combined.dropped == []
    np.testing.assert_array_equal(combined.table, 50 * weak)

    # no open route gives a zero table and no target
    combined = combine_phixs_routes([("a", closed)])
    assert combined.fractions == []
    np.testing.assert_array_equal(combined.table, closed)
    with pytest.raises(ValueError, match="at least one route"):
        combine_phixs_routes([])


def merge_routes_by_rate(routes, args, fractioncut: float = PHIXS_TARGET_FRACTION_CUT):
    """Call combine_phixs_routes_by_rate() with the options of args."""
    return combine_phixs_routes_by_rate(
        routes, args.optimaltemperature, args.phixsnuincrement, args.phixsinterpolation, fractioncut
    )


# the default options, and values that are different from each default
phixs_option_sets: list[dict[str, t.Any]] = [
    {},
    {"phixsinterpolation": "classic"},
    {"optimaltemperature": 20000, "phixsnuincrement": 0.05, "nphixspoints": 60},
    {"phixsinterpolation": "classic", "optimaltemperature": 3000, "phixsnuincrement": 0.02, "nphixspoints": 150},
]


@pytest.mark.parametrize("overrides", phixs_option_sets)
@pytest.mark.parametrize("threshold", [0.1, 1.0, 10.0])
def test_recombination_point_weights_give_the_integral_of_the_source(overrides, threshold):
    """The weights times a reduced table give the recombination integral of the source table.

    The source has a narrow resonance and a power-law tail. The integral goes from the threshold
    to the last output point, as in ARTIS. In classic mode, the last point has no weight.
    """
    args = phixs_args(**overrides)
    interpolation = args.phixsinterpolation
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    assert xgrid[-2] < 5.0
    x = np.unique(np.r_[np.linspace(1, 5.0, 1001), 1.005, 1.006, 1.007])
    sigma = x**-3 + 100 * np.maximum(0, 1 - np.abs((x - 1.006) / 0.001))
    reduced = reduce_phixs_tables_worker(
        args.optimaltemperature, xgrid, np.column_stack((threshold * x, sigma)), interpolation=interpolation
    )
    weights = recombination_point_weights(xgrid, threshold, args.optimaltemperature, interpolation)
    assert len(weights) == args.nphixspoints
    # the weight of a high point can underflow to zero for a high threshold
    assert weights[0] > 0.0
    assert np.all(weights >= 0.0)
    if interpolation == "classic":
        assert weights[-1] == 0.0
    # the quadrature of the cross section function of ARTIS
    assert weights @ reduced == pytest.approx(artis_recombination_integral(reduced, threshold, args), rel=1e-9)

    # the quadrature of the source: split at each source knot, so that it cannot miss the resonance
    knots = np.unique(np.r_[xgrid[:-1], x[x <= xgrid[-2]]])
    nodes, nodeweights = np.polynomial.legendre.leggauss(16)
    halfwidth = 0.5 * np.diff(knots)[:, None]
    sample = 0.5 * (knots[:-1] + knots[1:])[:, None] + halfwidth * nodes
    thermal = sample**2 * np.exp(-h_over_kb_in_K_sec * ryd_to_hz * threshold / args.optimaltemperature * (sample - 1))
    expected = np.sum(np.interp(sample, x, sigma) * thermal * halfwidth * nodeweights)
    assert weights @ reduced == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("overrides", phixs_option_sets)
def test_combine_phixs_routes_by_rate(overrides):
    """Each target that stays keeps the recombination integral of its route, and the fractions sum to 1."""
    args = phixs_args(**overrides)
    x = output_xgrid(args.nphixspoints, args.phixsnuincrement)[:-1]
    # a peak at the threshold, a broad route that is small at the threshold, and a faint route
    peak = 5.0 * np.exp(-(x - 1.0) / 0.05) + 0.1
    broad = 0.2 + 2.0 * (1.0 - np.exp(-(x - 1.0) / 0.5))
    faint = 0.001 * x**-3
    closed = np.zeros_like(x)
    routes = [("a", peak, 1.2), ("b", broad, 1.5), ("c", faint, 1.3), ("d", closed, 0.0)]
    combined = merge_routes_by_rate(routes, args)
    assert [target for target, _ in combined.fractions] == ["a", "b"]
    assert sum(fraction for _, fraction in combined.fractions) == pytest.approx(1.0)
    kept, expected_fractions, expected_table, expected_dropped = expected_route_merge(
        [peak, broad, faint], [1.2, 1.5, 1.3], args
    )
    assert kept == [0, 1]
    assert [fraction for _, fraction in combined.fractions] == pytest.approx(expected_fractions)
    np.testing.assert_allclose(combined.table, expected_table)
    # the value of a dropped target is its fraction when the cut removed it
    assert 0.0 < expected_dropped[2] <= PHIXS_TARGET_FRACTION_CUT
    assert combined.dropped == [("c", pytest.approx(expected_dropped[2]))]
    for (_, fraction), (_, reduced, threshold) in zip(combined.fractions, routes[:2], strict=True):
        assert artis_recombination_integral(fraction * combined.table, threshold, args) == pytest.approx(
            artis_recombination_integral(reduced, threshold, args)
        )
    # The plain sums give the broad route most of the cross section. The peak has a larger share
    # of the recombination integral.
    assert broad.sum() / (peak.sum() + broad.sum()) > 0.8
    assert dict(combined.fractions)["a"] > 2.0 * peak.sum() / (peak.sum() + broad.sum())
    # the input tables stay as they were
    np.testing.assert_array_equal(closed, np.zeros_like(x))
    assert peak[0] == pytest.approx(5.1)

    # One route gives its reduced table with no change, and the fraction 1. A view with a different
    # memory alignment can round a dot product differently, so the test uses such a view also.
    padded = np.zeros(len(peak) + 3)
    view = padded[1 : 1 + len(peak)]
    view[:] = peak
    for onetable in (peak, view):
        combined = merge_routes_by_rate([("a", onetable, 1.2)], args)
        assert combined.fractions == [("a", 1.0)]
        assert combined.dropped == []
        np.testing.assert_array_equal(combined.table, peak)
        assert not np.shares_memory(combined.table, onetable)
    # a target that the cut removes does not change the table of the one target that stays
    combined = merge_routes_by_rate([("a", view, 1.2), ("c", faint, 1.3)], args)
    assert combined.fractions == [("a", 1.0)]
    np.testing.assert_array_equal(combined.table, peak)

    # routes of one shape give the sum of the tables and the shares of the amplitudes, at each threshold
    combined = merge_routes_by_rate([("a", 3.0 * peak, 0.5), ("b", peak, 2.0)], args)
    assert [fraction for _, fraction in combined.fractions] == pytest.approx([0.75, 0.25])
    np.testing.assert_allclose(combined.table, 4.0 * peak)

    # Two routes have exactly the fraction of the cut, so they go. Only the first point is open, and
    # the amplitudes are powers of two, so each product and each quotient is exact.
    edgeonly = np.zeros_like(x)
    edgeonly[0] = 1.0
    exactroutes = [("a", 2.0 * edgeonly, 1.0), ("b", edgeonly, 1.0), ("c", edgeonly, 1.0)]
    combined = merge_routes_by_rate(exactroutes, args, fractioncut=0.25)
    assert combined.fractions == [("a", 1.0)]
    assert combined.dropped == [("b", 0.25), ("c", 0.25)]
    np.testing.assert_array_equal(combined.table, 2.0 * edgeonly)
    # with a cut below that fraction, each of the three stays
    combined = merge_routes_by_rate(exactroutes, args, fractioncut=0.2)
    assert combined.fractions == [("a", 0.5), ("b", 0.25), ("c", 0.25)]
    assert combined.dropped == []
    np.testing.assert_array_equal(combined.table, 4.0 * edgeonly)

    # each of 50 equal targets stays, because each has the largest fraction
    combined = merge_routes_by_rate([(target, edgeonly, 1.0) for target in range(50)], args)
    assert [target for target, _ in combined.fractions] == list(range(50))
    assert [fraction for _, fraction in combined.fractions] == pytest.approx([0.02] * 50)
    assert combined.dropped == []
    np.testing.assert_allclose(combined.table, 50 * edgeonly)

    # The cut repeats. The route C opens far above its threshold, so it goes first. The fraction of
    # B is above the cut with C in the table, and below the cut with no C.
    ones = np.ones_like(x)
    step = 2.0 * (x >= 2.0)
    tables, thresholds = [ones, 0.015 * ones, step], [0.05, 5.0, 5.0]
    combined = merge_routes_by_rate(list(zip("ABC", tables, thresholds, strict=True)), args)
    kept, expected_fractions, expected_table, expected_dropped = expected_route_merge(tables, thresholds, args)
    assert [target for target, _ in combined.fractions] == ["ABC"[index] for index in kept]
    assert [fraction for _, fraction in combined.fractions] == pytest.approx(expected_fractions)
    np.testing.assert_allclose(combined.table, expected_table)
    assert combined.dropped == [
        ("ABC"[index], pytest.approx(value)) for index, value in sorted(expected_dropped.items())
    ]
    assert all(fraction > PHIXS_TARGET_FRACTION_CUT for _, fraction in combined.fractions)
    if not overrides:
        assert combined.fractions == [("A", 1.0)]
        assert combined.dropped == [("B", pytest.approx(0.014778, abs=1e-6)), ("C", pytest.approx(0.0, abs=1e-12))]

    # A route with a cross section only at points with a weight of zero has a recombination integral
    # of zero. It goes, although its table is the larger one. The weight underflows for a threshold of 1e6 Ryd.
    lastonly = np.zeros_like(x)
    lastonly[-2] = 1.0
    combined = merge_routes_by_rate([("a", lastonly, 1.0), ("b", 3.0 * lastonly, 1e6)], args)
    assert combined.fractions == [("a", 1.0)]
    assert combined.dropped == [("b", 0.0)]
    np.testing.assert_array_equal(combined.table, lastonly)
    # if each open route has an integral of zero, the plain sums give the fractions
    combined = merge_routes_by_rate([("a", 3.0 * lastonly, 1e6), ("b", lastonly, 1e6)], args)
    assert combined.fractions == [("a", 0.75), ("b", 0.25)]
    np.testing.assert_array_equal(combined.table, 4.0 * lastonly)
    # In classic mode the last point has no weight, so this case also takes the plain sums there.
    finalonly = np.zeros_like(x)
    finalonly[-1] = 1.0
    combined = merge_routes_by_rate([("a", 3.0 * finalonly, 1.0), ("b", finalonly, 1.0)], args)
    assert [fraction for _, fraction in combined.fractions] == pytest.approx([0.75, 0.25])
    np.testing.assert_allclose(combined.table, 4.0 * finalonly)

    # no open route gives a zero table and no target
    combined = merge_routes_by_rate([("a", closed, 0.0)], args)
    assert combined.fractions == []
    assert combined.dropped == []
    np.testing.assert_array_equal(combined.table, closed)
    with pytest.raises(ValueError, match="at least one route"):
        merge_routes_by_rate([], args)


def test_reduce_phixs_tables_worker():
    """The downsample of a cross section table keeps the recombination rate at the optimisation temperature."""
    nphixspoints = 100
    phixsnuincrement = 0.03
    temperature = 6000.0
    sigma_0 = 4.0
    xgrid = output_xgrid(nphixspoints, phixsnuincrement)

    # dense input table with a hydrogenic-like sigma_0 * (E_threshold / E)**3 cross section
    energyryd = np.linspace(1.0, 1.0 + phixsnuincrement * (nphixspoints + 1) * 2, 5000)
    tablein = np.column_stack([energyryd, sigma_0 * (energyryd[0] / energyryd) ** 3])

    reduced = reduce_phixs_tables_worker(temperature, xgrid, tablein)
    assert len(reduced) == nphixspoints
    assert abs(reduced[0] / sigma_0 - 1) < 0.05
    assert np.all(np.diff(reduced) < 0)

    # a constant cross section must stay exact
    tablein_const = np.column_stack([energyryd, np.full_like(energyryd, 2.5)])
    reduced_const = reduce_phixs_tables_worker(temperature, xgrid, tablein_const)
    assert np.allclose(reduced_const, 2.5, rtol=1e-6)


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
@pytest.mark.parametrize("threshold", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("source_end", [1.5, 5.0])
def test_reduce_phixs_tables_preserves_the_artis_integral(interpolation, threshold, source_end):
    """The ARTIS representation keeps the rate of a narrow source resonance and a power-law tail."""
    xgrid = output_xgrid(100, 0.03)
    x = np.unique(np.r_[np.linspace(1, source_end, 1001), 1.005, 1.006, 1.007])
    sigma = x**-3 + 100 * np.maximum(0, 1 - np.abs((x - 1.006) / 0.001))
    table = np.column_stack((threshold * x, sigma))
    reduced = reduce_phixs_tables_worker(6000, xgrid, table, interpolation=interpolation)
    assert np.all(reduced >= 0)
    # The two-point case has the same finite interval as the consumer.
    for npoints in (2, 100):
        grid = output_xgrid(npoints, 0.03)
        values = reduce_phixs_tables_worker(6000, grid, table, interpolation=interpolation)
        # ARTIS reads the printed values as float, with a conversion from Mb to cm^2.
        printed = np.array([float(f"{value:16.8E}") for value in values], dtype=np.float32)
        values = (printed * 1e-18).astype(float) / 1e-18
        # Split at every source knot and output knot. Quadrature then cannot miss the narrow resonance.
        knots = np.unique(np.r_[grid[:-1], x[(x >= 1) & (x <= grid[-2])]])
        nodes, weights = np.polynomial.legendre.leggauss(16)
        mid = 0.5 * (knots[:-1] + knots[1:])
        halfwidth = 0.5 * np.diff(knots)
        sample = mid[:, None] + halfwidth[:, None] * nodes
        quadrature = halfwidth[:, None] * weights
        thermal = sample**2 * np.exp(-h_over_kb_in_K_sec * ryd_to_hz * threshold / 6000 * (sample - 1))
        source = np.interp(sample, x, sigma)
        beyond = sample > x[-1]
        source[beyond] = sigma[-1] * (x[-1] / sample[beyond]) ** 3
        if interpolation == "linear":
            output = np.interp(sample, grid[:-1], values)
        else:
            indices = np.searchsorted(grid[:-1], sample, side="right") - 1
            output = values[indices]
        expected = np.sum(source * thermal * quadrature)
        actual = np.sum(output * thermal * quadrature)
        assert actual == pytest.approx(expected, rel=1e-6)


def test_reduce_phixs_tables_with_a_source_step_at_the_last_point():
    """A step at the last point changes only the classic value of the interval above that point."""
    grid = output_xgrid(4, 0.1)
    table = np.array([[1.0, 2.0], [grid[-2], 2.0], [grid[-2], 200.0], [2.0, 200.0]])
    linear = reduce_phixs_tables_worker(6000, grid, table)
    classic = reduce_phixs_tables_worker(6000, grid, table, interpolation="classic")
    assert linear == pytest.approx([2.0] * 4)
    assert classic == pytest.approx([2.0, 2.0, 2.0, 200.0])


def test_reduce_phixs_tables_worker_weight_does_not_underflow():
    """A high threshold at a low temperature must still give the weighted average of the bin.

    The weight nu**2 exp(-h nu / k T) underflows to zero for h nu / k T above 745. The worker
    subtracts the lowest frequency of the bin from nu, which keeps the weight at 1.0 or below.
    Without the subtraction each such bin gets the unweighted mean of its samples.
    """
    nphixspoints = 100
    phixsnuincrement = 0.03
    temperature = 500.0
    threshold_ryd = 30.7 / ryd_to_ev
    binindex = 50

    # the edges of one output bin, as the worker computes them
    xgrid = output_xgrid(nphixspoints, phixsnuincrement)
    enlow = 0.5 * (xgrid[binindex - 1] + xgrid[binindex]) * threshold_ryd
    enhigh = 0.5 * (xgrid[binindex] + xgrid[binindex + 1]) * threshold_ryd

    # a cross section that steps up by a factor of 100 at the middle of that bin
    energyryd = np.linspace(threshold_ryd, 5.0 * threshold_ryd, 20001)
    sigma_low = 1.0
    sigma_high = 100.0
    tablein = np.column_stack([energyryd, np.where(energyryd < 0.5 * (enlow + enhigh), sigma_low, sigma_high)])

    reduced = reduce_phixs_tables_worker(temperature, xgrid, tablein)

    # the weight falls by exp(-10.7) over the first half of the bin, so the low edge dominates
    assert abs(reduced[binindex] - sigma_low) < 0.05
    # the unweighted mean of the bin is about 50, which is what the underflow gave before
    assert reduced[binindex] < 0.1 * (sigma_low + sigma_high)


def test_reduce_phixs_tables_worker_rejects_unsorted_table():
    """A table that decreases in energy must raise, because the worker interpolates in energy."""
    energyryd = np.array([1.0, 1.2, 1.1, 1.3])
    tablein = np.column_stack([energyryd, np.full_like(energyryd, 2.0)])
    with pytest.raises(ValueError, match="decreases"):
        reduce_phixs_tables_worker(6000.0, output_xgrid(100, 0.03), tablein)


@pytest.mark.parametrize("badenergy", [float("inf"), float("nan")])
def test_reduce_phixs_tables_worker_rejects_an_energy_that_is_not_finite(badenergy):
    """An infinite last energy passes the order test, and the averages of the last intervals are then wrong."""
    energyryd = np.array([1.0, 2.0, badenergy])
    tablein = np.column_stack([energyryd, np.ones_like(energyryd)])
    with pytest.raises(ValueError, match="A source energy is not finite at row 3"):
        reduce_phixs_tables_worker(6000.0, output_xgrid(100, 0.03), tablein)


def test_reduce_phixs_tables_names_the_key_of_a_bad_table():
    """A negative cross section must raise, and the message must name the key of the table.

    reduce_phixs_tables() holds the keys, and the worker gets one table. The worker must
    therefore receive the key of its own table.
    """
    from artisatomic.phixs import reduce_phixs_tables

    energyryd = np.linspace(1.0, 20.0, 500)
    tablein = np.column_stack([energyryd, np.full_like(energyryd, -1.0)])
    with pytest.raises(ValueError, match=r"source cross section.*'Fe I 3d7 a4F'"):
        reduce_phixs_tables({"Fe I 3d7 a4F": tablein}, 6000.0, 100, 0.03)

    # a key alone does not say which ion or which file the table came from, so a caller can
    # give a label as well
    with pytest.raises(ValueError, match=r"Z=26 Fe I phot_data.*'Fe I 3d7 a4F'"):
        reduce_phixs_tables({"Fe I 3d7 a4F": tablein}, 6000.0, 100, 0.03, label="Z=26 Fe I phot_data")

    # parallel_map() runs a batch of more than 32 tables in the pool, so the key must
    # reach the worker there too, and the error must come back with its message
    goodtable = np.column_stack([energyryd, np.full_like(energyryd, 1.0)])
    tables = {f"level {i}": goodtable for i in range(40)}
    tables["bad level"] = tablein
    with pytest.raises(ValueError, match=r"source cross section.*'bad level'"):
        reduce_phixs_tables(tables, 6000.0, 100, 0.03)


def adf04_sample_path() -> Path:
    """Return the path of the committed ADAS adf04 sample."""
    return (PYDIR / ".." / "atomic-data-adas" / "co_tyndall_test_sample" / "adf04_v1").resolve()


def test_read_adf04():
    """An adf04 file yields levels and effective collision strengths keyed by zero-based level ids."""
    flog = io.StringIO()
    ionization_energy_ev, energylevels, dfupsilon, _ = readadasdata.read_adf04(adf04_sample_path(), flog, 5010.0, 27, 3)
    # the value of the file header. read_adas_levels_and_transitions() replaces it for Co III.
    assert abs(ionization_energy_ev - 40.964007) < 1e-5
    assert len(energylevels) == 262
    assert len(dfupsilon) == 235
    level1 = energylevels[0]
    assert level1 is not None
    assert level1.levelname == "3s23p63d7(4F)_4Fe[9/2]_id=1"
    assert level1.energyabovegsinpercm == 0.0
    assert level1.g == 10.0
    assert level1.parity == 0


def test_is_adf04_terminator():
    """The terminator test reads the first field, so padding and negative values do not confuse it."""
    for line in ("   -1\n", "  -1\n", "-1\n", "\t-1\n", "  -1  -1\n"):
        assert readadasdata.is_adf04_terminator(line)

    for line in ("  -1.0E+00 no data for this pair\n", "  -10  3 1.0\n", "\n", "   1   2 1.0+00\n"):
        assert not readadasdata.is_adf04_terminator(line)


def read_adf04_sample_lines() -> list[str]:
    """Return the lines of the committed adf04 sample. It holds a part of the collision rows, and the two -1 rows."""
    with xopen_check_extension(adf04_sample_path()) as fsample:
        return fsample.readlines()


def test_read_adf04_stops_at_the_collision_terminator(tmp_path):
    """The reader stops at the "-1" row, and skips the rows of a different process."""
    lines = read_adf04_sample_lines()
    # an ADAS process-code row sits inside the collision block; the trailer follows the terminator
    processrow = "R  1  +1" + " 3.24-13" * 22 + "\n"
    # A comment line ends the block also. The row after the terminator comes before the comment
    # lines, so only the terminator keeps that row out of the block.
    trailer = ["  -1\n", "  -1  -1\n", "   1   2 9.99+99\n", "C-----\n", "C PRODUCER: test\n"]
    assert lines[-2:] == ["  -1\n", "  -1  -1\n"]
    filepath = tmp_path / "27_3.adf04"
    filepath.write_text("".join([*lines[:-2], processrow, *trailer]))

    flog = io.StringIO()
    _, energylevels, dfupsilon, _ = readadasdata.read_adf04(filepath, flog, 5010.0, 27, 3)
    assert len(energylevels) == 262
    assert len(dfupsilon) == 235
    assert "WARNING" not in flog.getvalue()
    assert "The reader skipped 1 collision rows that are not an electron impact excitation." in flog.getvalue()
    assert "The levels, the transitions and the collision strengths come from " in flog.getvalue()


def test_read_adf04_keeps_the_rows_after_a_negative_value(tmp_path):
    """A row that starts with a negative number is not the terminator, so the block continues."""
    lines = read_adf04_sample_lines()
    middle = 264 + (len(lines) - 264) // 2
    filepath = tmp_path / "27_3.adf04"
    filepath.write_text("".join([*lines[:middle], "  -1.0E+00 no data for this pair\n", *lines[middle:]]))

    flog = io.StringIO()
    _, _, dfupsilon, _ = readadasdata.read_adf04(filepath, flog, 5010.0, 27, 3)
    assert len(dfupsilon) == 235


def test_rename_old_data_directory(tmp_path, capsys):
    """The reader renames atomic-data-qub, or it merges its files into the new directory."""
    old, new = tmp_path / "atomic-data-qub", tmp_path / "atomic-data-adas"
    readadasdata.rename_old_data_directory(old, new)  # no old directory: nothing to do
    assert not new.exists()

    old.mkdir()
    (old / "26_3.adf04").write_text("a", encoding="utf-8")
    readadasdata.rename_old_data_directory(old, new)
    assert not old.exists()
    assert (new / "26_3.adf04").read_text(encoding="utf-8") == "a"

    # After an update of the repository, the new directory holds the tracked files. The sample
    # directory is then in the two directories, and the Finder writes .DS_Store into each.
    (old / "co_tyndall_test_sample").mkdir(parents=True)
    (old / "co_tyndall_test_sample" / "untracked.gz").write_text("untracked", encoding="utf-8")
    (old / "co_tyndall").mkdir()
    (old / "26_3.adf04").write_text("old", encoding="utf-8")
    (new / "co_tyndall_test_sample").mkdir()
    (new / "co_tyndall_test_sample" / "adf04_v1.gz").write_text("tracked", encoding="utf-8")
    for directory in (old, new):
        (directory / ".DS_Store").write_text("", encoding="utf-8")
    capsys.readouterr()
    readadasdata.rename_old_data_directory(old, new)
    assert (new / "co_tyndall").is_dir()
    assert (new / "co_tyndall_test_sample" / "untracked.gz").read_text(encoding="utf-8") == "untracked"
    assert (new / "co_tyndall_test_sample" / "adf04_v1.gz").read_text(encoding="utf-8") == "tracked"
    # the function does not replace a file of the new directory, and it names the file that stays
    assert (new / "26_3.adf04").read_text(encoding="utf-8") == "a"
    assert [path.name for path in old.rglob("*")] == ["26_3.adf04"]
    output = capsys.readouterr().out
    assert "keeps these files" in output
    assert "26_3.adf04" in output


def test_rename_old_data_directory_does_not_move_the_data_of_a_symbolic_link(tmp_path, capsys):
    """A link to a shared directory keeps its data, and a failure of the rename does not stop the run."""
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "26_3.adf04").write_text("a", encoding="utf-8")
    old, new = tmp_path / "atomic-data-qub", tmp_path / "atomic-data-adas"
    old.symlink_to(shared, target_is_directory=True)

    new.mkdir()
    readadasdata.rename_old_data_directory(old, new)
    assert old.is_symlink()
    assert (shared / "26_3.adf04").exists()
    assert not list(new.iterdir())
    assert "is a symbolic link" in capsys.readouterr().out

    new.rmdir()
    readadasdata.rename_old_data_directory(old, new)
    assert new.is_symlink()
    assert not old.is_symlink()
    assert (shared / "26_3.adf04").exists()

    # a file has the new name: the old directory keeps its files, and no exception comes out
    old.mkdir()
    (old / "27_3.adf04").write_text("b", encoding="utf-8")
    new.unlink()
    new.write_text("", encoding="utf-8")
    readadasdata.rename_old_data_directory(old, new)
    assert (old / "27_3.adf04").exists()


def test_extend_ion_list_finds_a_compressed_adf04(tmp_path, monkeypatch):
    """Ion discovery must find an adf04 file that is compressed.

    The OPEN-ADAS Ca III file is the test file of the Eissner notation. The built-in selection does
    not take it, so a default run takes CMFGEN Ca III.
    """
    import shutil

    # a folder with the two tracked files, so that a private file of the real folder cannot change the result
    for name in ("38_1.adf04.zst", "20_3.adf04.zst"):
        shutil.copy(readadasdata.adaspath / name, tmp_path / name)
    monkeypatch.setattr(readadasdata, "adaspath", tmp_path)
    ions = readadasdata.extend_ion_list({})
    assert (38, [(1, "adas")]) in ions
    assert all(atomic_number != 20 for atomic_number, _ in ions)


def test_convert_eissner_to_standard():
    """The converter gives the standard notation of the documented example and of a Ca III level."""
    assert convert_eissner_to_standard("521522563524565") == "1s22s22p63s23p6"
    assert convert_eissner_to_standard("522563524555516") == "2s22p63s23p53d1"
    # the order of the AUTOSTRUCTURE files: 9=4d, A=4f, B=5s. The first shell can give q alone.
    assert convert_eissner_to_standard("51951A51B") == "4d14f15s1"
    assert convert_eissner_to_standard("21522") == "1s22s2"
    assert convert_eissner_to_standard("21") == "1s2"
    assert convert_eissner_to_standard("3A52B") == "4f35s2"
    # the order of the specification: 9=4d, 0=4f, A=5s
    assert convert_eissner_to_standard("51951051A", "specification") == "4d14f15s1"
    # "520" has the shell character that only the specification uses. The last three give a
    # shell more electrons than it holds (1s9, 1s14, 2s6).
    for malformed in ("521junk", "501", "651", "520", "591", "641", "62"):
        assert not is_eissner_config(malformed)
        with pytest.raises(ValueError, match="Not an Eissner configuration"):
            convert_eissner_to_standard(malformed)


def test_eissner_total_l_is_possible():
    """The total L of a level shows which order of the Eissner shell characters a file uses."""
    from artisatomic.levelnames import eissner_total_l_is_possible

    # 1s 4f has L = 3, and 1s 5s has L = 0 (the OPEN-ADAS file for He-like C)
    assert eissner_total_l_is_possible("51151A", 3)
    assert eissner_total_l_is_possible("51151B", 0)
    assert not eissner_total_l_is_possible("51151A", 0)
    assert eissner_total_l_is_possible("51151A", 0, "specification")
    # 3p5 4f gives L = 2, 3 or 4 (the Ca III file). With the order of the specification it is 3p5 5s, with L = 1.
    config = "52256352455551A"
    assert [total_l for total_l in range(6) if eissner_total_l_is_possible(config, total_l)] == [2, 3, 4]
    assert [total_l for total_l in range(6) if eissner_total_l_is_possible(config, total_l, "specification")] == [1]
    # closed shells have L = 0, and one hole in a p shell has L = 1
    assert [total_l for total_l in range(3) if eissner_total_l_is_possible("521522563", total_l)] == [0]
    assert [total_l for total_l in range(3) if eissner_total_l_is_possible("521522553", total_l)] == [1]
    # for 3d3 the test is only an upper limit: 2 + 2 + 1
    assert eissner_total_l_is_possible("536", 5)
    assert not eissner_total_l_is_possible("536", 6)
    assert eissner_total_l_is_possible("4p65s2", 0)  # not Eissner notation: no test


def test_expand_standard_config_expands_only_a_real_subshell():
    """A letter is an occupation only in a word that can be a subshell: n > l and q <= 2(2l+1)."""
    assert expand_standard_config("3p6 3da") == "3p6 3d10"
    assert expand_standard_config("4fe") == "4f14"
    assert expand_standard_config("as1") == "10s1"
    # each word decides for itself, so a bare "4s" does not stop the expansion of "3da"
    assert expand_standard_config("3s2 3p6 3da 4s") == "3s2 3p6 3d10 4s"
    assert expand_standard_config("3s2  3p6 3da ") == "3s2  3p6 3d10 "
    # a term with its parity, an occupation above the capacity of the shell, and a label with no digit
    for label in ("3d7 4fo", "2po", "4ff", "3dd", "1ss", "3pa", "grd", "ion", "spd", "3da4p", ""):
        assert expand_standard_config(label) == label


def make_adf04(levels: t.Sequence[str], rows: t.Sequence[str], *, header: str, temperatures: str) -> str:
    """Return the text of a minimal adf04 file: the header, the levels, the temperatures and the collision rows."""
    return "\n".join([header, *levels, "   -1", temperatures, *rows, "  -1", "  -1  -1", ""])


hydrogen_header = "H+ 0         1         1    109679."
hydrogen_levels = ("    1 1S                 (2)0( 0.5)        0.", "    2 2P                 (2)1( 2.5)    82303.")
two_temperatures = " 1.00    3       5.80+03 1.16+04"


def write_hydrogen_adf04(
    tmp_path: Path,
    rows: t.Sequence[str],
    *,
    levels: t.Sequence[str] = hydrogen_levels,
    header: str = hydrogen_header,
    temperatures: str = two_temperatures,
) -> Path:
    """Write a minimal H I adf04 file and return its path."""
    filepath = tmp_path / "1_1.adf04"
    filepath.write_text(make_adf04(levels, rows, header=header, temperatures=temperatures), encoding="utf-8")
    return filepath


def read_hydrogen_adf04(tmp_path: Path, rows: t.Sequence[str], **parts: t.Any) -> dict[tuple[int, int], float]:
    """Write a minimal H I adf04 file and return the upsilon values at 5000 K."""
    return upsilon_dict(
        readadasdata.read_adf04(write_hydrogen_adf04(tmp_path, rows, **parts), io.StringIO(), 5000.0, 1, 1)[2]
    )


def test_read_adf04_header():
    """The parent term and the element symbol are optional, and the numbers of the header must agree."""
    read_header = readadasdata._read_adf04_header  # ruff: ignore[private-member-access]
    for line, atomic_number, ion_stage in (
        ("H+ 0         1         1    109679.\n", 1, 1),
        ("H+ 0         1         1    109679\n", 1, 1),
        ("HE+ 0         2         1    109679.0000\n", 2, 1),
        ("C + 3         6         4    109679.0(1S)  2931440.0(3S)\n", 6, 4),
        ("  + 2        26         3    109679.(6S)\n", 26, 3),
    ):
        assert read_header(line, atomic_number, ion_stage, "x.adf04") == pytest.approx(13.5984, abs=1e-3)
    with pytest.raises(ValueError, match="Ion stage"):
        read_header("H+ 0         1         1    109679.\n", 1, 2, "x.adf04")
    # the header gives the ion charge and the ion stage, and they must agree
    with pytest.raises(ValueError, match="ion charge 7"):
        read_header("Sr+ 7        38         1     45932.2036(  )\n", 38, 1, "x.adf04")
    # a number in a different form must not give its first digits
    for number in ("4.10+05(1s)", "1.0E+06(1s)", "1.43175D+04", "109,679."):
        with pytest.raises(ValueError, match="Cannot read the adf04 header line"):
            read_header(f"Ca+ 2        20         3    {number}\n", 20, 3, "x.adf04")


def test_adf04_level_regex():
    """The regex takes the first "(2S+1)L(J)" group, and the energy must be a full number."""
    level_regex = readadasdata.adf04_level_regex
    line = "    7 3D7 4S1            (5)2( 4.0)     439.0279  (3)1( 2) 12"
    levelmatch = level_regex.match(line)
    assert levelmatch is not None
    assert levelmatch.groups() == ("7", "3D7 4S1", "5", "2", "4.0", "439.0279")
    # the free text of the specification can start directly after the energy
    for tail, energy in (("0.0(3P)", "0.0"), ("439.0279X", "439.0279"), ("0.0{1}1.000", "0.0"), ("82303.", "82303.")):
        levelmatch = level_regex.match(f"    1 1S2 2S1            (2)0( 0.5)        {tail}")
        assert levelmatch is not None
        assert levelmatch[6] == energy
    # an energy in exponent form must not give its first digits
    for energy in ("4.39+02", "1.43175+04", "1.0E+03"):
        assert level_regex.match(f"    2 3S2 3P6 3D6       (5)2( 3.0)      {energy}") is None


def test_read_adf04_process_code_and_touching_values(tmp_path):
    """A row with the process code "1" in column 1 is a collision row, and fixed columns separate two values."""
    filepath = write_hydrogen_adf04(tmp_path, ["1  2   1 6.27+08 4.29-01 5.29-01-3.01-02"])
    assert upsilon_dict(readadasdata.read_adf04(filepath, io.StringIO(), 5000.0, 1, 1)[2]) == {
        (0, 1): pytest.approx(0.429)
    }
    # the last upsilon touches the Born limit
    assert upsilon_dict(readadasdata.read_adf04(filepath, io.StringIO(), 1e6, 1, 1)[2]) == {
        (0, 1): pytest.approx(0.529)
    }


def test_read_adf04_temperature_line(tmp_path):
    """The reader takes ITYP and the temperatures from the fixed columns, and it stops for a different layout."""
    rows = ["   2   1 6.27+08 4.29-01 5.29-01"]
    # ZEFF can be blank, ITYP is a number, and the 6 columns before the temperatures have no use
    for temperatures in (
        "         3       5.80+03 1.16+04",
        " 1.00   03       5.80+03 1.16+04",
        " 1.00    3 zz    5.80+03 1.16+04",
    ):
        assert read_hydrogen_adf04(tmp_path, rows, temperatures=temperatures) == {(0, 1): pytest.approx(0.429)}
    for temperatures, message in (
        (" 1.00    1       5.80+03 1.16+04", "ITYP field must be 3, and it is '1'"),
        (" 1.00    3", "names no temperatures"),
        # free format, and values that are 9 columns wide: the rows of such a file are not in the fixed columns
        (" 1.00    3   5.80+03  1.16+04", "fixed columns of the adf04 specification"),
        (" 1.00    3        5.800+03 1.160+04", "fixed columns of the adf04 specification"),
        (" 1.00    3       5.80+03 1.16+04       X", "temperature that is not a number"),
        (" 1.00    3       1.0D+03 1.16+04", "temperature that is not a number"),
    ):
        with pytest.raises(ValueError, match=message) as excinfo:
            read_hydrogen_adf04(tmp_path, rows, temperatures=temperatures)
        assert "1_1.adf04" in str(excinfo.value)

    truncated = tmp_path / "truncated.adf04"
    truncated.write_text("\n".join([hydrogen_header, *hydrogen_levels, "   -1", ""]), encoding="utf-8")
    with pytest.raises(ValueError, match="ends before the line that gives the temperatures"):
        readadasdata.read_adf04(truncated, io.StringIO(), 5000.0, 1, 1)


def test_read_adf04_file_index_columns(tmp_path):
    """A file index is a Fortran integer at the right of its columns, and the level count decides the use of column 1."""
    levels = [f"{i:5d} 1S                 (2)0( 0.5) {i - 1:12d}." for i in range(1, 1202)]
    wide_header = "H+ 0         1         1  99999999."
    values = " 6.27+08 4.29-01 5.29-01"
    # more than 999 levels: columns 1 to 4 are the file index, and "1 23" is a process code and a file index
    rows = ["1123   5 6.27+08 1.00-01 9.00-01", "1 23   9 6.27+08 2.00-01 9.00-01", "   7   5 6.27+08 3.00-01 9.00-01"]
    upsilons = read_hydrogen_adf04(tmp_path, rows, levels=levels, header=wide_header)
    assert upsilons == {(4, 1122): pytest.approx(0.1), (8, 22): pytest.approx(0.2), (4, 6): pytest.approx(0.3)}
    # a file index above the number of levels stops the run. It is not a process code and a smaller file index.
    with pytest.raises(ValueError, match="file indices 6, 3999"):
        read_hydrogen_adf04(tmp_path, ["3999   6" + values], levels=levels, header=wide_header)

    # 200 levels: column 1 is the process code, so "1123" is level 123. The reader cannot parse the
    # other rows. They have a zero at the left, an integer at the left of its columns, the process
    # code "4", and a sign.
    rows = ["1123   5", "2005   1", "42     1", "4 12   1", "   9  +1"]
    filepath = write_hydrogen_adf04(tmp_path, [row + values for row in rows], levels=levels[:200])
    flog = io.StringIO()
    assert sorted(upsilon_dict(readadasdata.read_adf04(filepath, flog, 5000.0, 1, 1)[2])) == [(4, 122)]
    assert "The reader skipped 4 collision rows that it could not parse." in flog.getvalue()


five_column_line = "The reader takes each file index of a collision row from 5 columns (2i5)."
other_layout_line = "collision rows are in the other layout"


def read_adf04_rows(
    tmp_path: Path, rows: t.Sequence[str], levelcount: int, temperature: float = 5800.0, **parts: t.Any
) -> tuple[pl.DataFrame, pl.DataFrame, str]:
    """Read a minimal H I adf04 file. Return the upsilon values, the collision rows and the comment lines of transitiondata.txt."""
    levels = [f"{i:5d} 1S                 (2)0( 0.5) {i - 1:12d}." for i in range(1, levelcount + 1)]
    flog = IonLog(io.StringIO())
    filepath = write_hydrogen_adf04(tmp_path, rows, levels=levels, **parts)
    _, _, dfupsilon, collisiondf = readadasdata.read_adf04(filepath, flog, temperature, 1, 1)
    return dfupsilon, collisiondf, "\n".join(flog.comments["transitiondata"])


def test_read_adf04_reads_a_file_index_in_five_columns(tmp_path):
    """Some files give each file index of a collision row in 5 columns, so each value is 2 columns to the right."""
    # the A-value, the upsilon at each of the two temperatures, and a last value that touches the upsilon before it
    values = {
        (2, 1): " 6.27+08 4.29-01 5.29-01-3.01-02",
        (12, 3): " 1.00-30 1.11+00 9.99-01 0.00+00",
        (123, 45): " 4.60-03 2.35+00 2.36+00 0.00+00",
    }
    rows = {
        width: [f"{upper:{width}d}{lower:{width}d}{text}" for (upper, lower), text in values.items()]
        for width in (4, 5)
    }
    assert rows[5][1] == "   12    3 1.00-30 1.11+00 9.99-01 0.00+00"
    collision_schema = {"upper": pl.Int64, "lower": pl.Int64, "avalue": pl.Float64, "upsilon": pl.Float64}
    # the line with the temperatures of such a file is in the fixed columns of the specification
    for temperature, upsilons in ((5800.0, (0.429, 1.11, 2.35)), (11600.0, (0.529, 0.999, 2.36))):
        dfupsilon, collisiondf, comments = read_adf04_rows(tmp_path, rows[5], 123, temperature)
        assert five_column_line in comments
        assert "could not parse" not in comments
        assert other_layout_line not in comments
        assert upsilon_dict(dfupsilon) == dict(
            zip(((0, 1), (2, 11), (44, 122)), (pytest.approx(upsilon) for upsilon in upsilons), strict=True)
        )
        # 1e-30 has no tolerance: the caller makes a radiative line only from an A-value above 2e-30
        assert collisiondf.select("upper", "lower", "avalue").rows() == [
            (2, 1, pytest.approx(6.27e8)),
            (12, 3, 1e-30),
            (123, 45, pytest.approx(4.6e-3)),
        ]
        dfupsilon_spec, collisiondf_spec, comments_spec = read_adf04_rows(tmp_path, rows[4], 123, temperature)
        assert five_column_line not in comments_spec
        # DataFrame.equals() does not compare the data type of a number
        assert collisiondf.schema == collision_schema
        assert collisiondf_spec.schema == collision_schema
        assert dfupsilon.equals(dfupsilon_spec)
        assert collisiondf.equals(collisiondf_spec)

    # The layout is a property of the file. The reader does not read a row of the other layout, and it says so.
    specification_row = "   7   5 6.27+08 3.00-01 9.00-01"
    dfupsilon, _, comments = read_adf04_rows(tmp_path, [*rows[5], specification_row], 123)
    assert sorted(upsilon_dict(dfupsilon)) == [(0, 1), (2, 11), (44, 122)]
    assert five_column_line in comments
    assert "WARNING: 1 collision rows are in the other layout, with each file index in 4 columns." in comments
    assert "The reader skipped 1 collision rows that it could not parse." in comments
    # the layout of the specification wins if each layout has the same count of rows
    dfupsilon, _, comments = read_adf04_rows(tmp_path, [rows[5][0], specification_row], 123)
    assert upsilon_dict(dfupsilon) == {(4, 6): pytest.approx(0.3)}
    assert five_column_line not in comments
    assert "WARNING: 1 collision rows are in the other layout, with each file index in 5 columns." in comments


def test_read_adf04_reads_asterisks_and_short_rows_in_five_columns(tmp_path):
    """A 5-column row with asterisks, or with no value at the selected temperature, reads as a row of the specification."""
    # asterisks at the selected temperature, asterisks in place of the A-value, a row that stops after its A-value
    values = {
        (2, 1): " 6.27+08******** 5.29-01",
        (3, 1): "******** 4.29-01 5.29-01",
        (4, 1): " 6.27+08",
        (5, 2): " 1.00-30 1.11+00 9.99-01",
    }
    frames = {}
    for width in (4, 5):
        rows = [f"{upper:{width}d}{lower:{width}d}{text}" for (upper, lower), text in values.items()]
        dfupsilon, collisiondf, comments = read_adf04_rows(tmp_path, rows, 5)
        assert upsilon_dict(dfupsilon) == {(0, 2): pytest.approx(0.429), (1, 4): pytest.approx(1.11)}
        assert collisiondf.rows() == [
            (2, 1, pytest.approx(6.27e8), None),
            (3, 1, None, pytest.approx(0.429)),
            (4, 1, pytest.approx(6.27e8), None),
            (5, 2, 1e-30, pytest.approx(1.11)),
        ]
        assert (five_column_line in comments) == (width == 5)
        assert "1 collision rows have asterisks in place of the A-value, so they give no radiative line." in comments
        assert "The first has the file indices 1 -> 3." in comments
        assert "1 collision rows have asterisks in place of the value at the selected temperature" in comments
        assert "The first has the file indices 1 -> 2." in comments
        assert "1 collision rows have no value at the selected temperature." in comments
        assert "could not parse" not in comments
        frames[width] = (dfupsilon, collisiondf)
    assert frames[5][0].equals(frames[4][0])
    assert frames[5][1].equals(frames[4][1])


def test_read_adf04_layout_needs_a_complete_a_value(tmp_path):
    """A row is in a layout only if the columns of that layout give its file indices and a complete A-value."""
    specification_rows = ["   2   1 6.27+08 4.29-01 5.29-01", "   3   1 6.27+08 3.00-01 5.29-01"]
    # These rows have file indices in 5 columns and values in 9 columns, so they are in no layout.
    # They are the larger group, and the reader still reads the rows in the layout of the specification.
    for other_rows in (
        [f"{upper:5d}    1 6.27E+08 4.29E-01 5.29E-01" for upper in (5, 6, 7)],
        [f"{upper:5d}    1 6.27E+08" for upper in (5, 6, 7)],
    ):
        dfupsilon, collisiondf, comments = read_adf04_rows(tmp_path, [*other_rows, *specification_rows], 30)
        assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(0.429), (0, 2): pytest.approx(0.3)}
        assert collisiondf.select("upper", "lower").rows() == [(2, 1), (3, 1)]
        assert five_column_line not in comments
        assert other_layout_line not in comments
        assert "The reader skipped 3 collision rows that it could not parse." in comments

    # A file with only such rows stops at each temperature. A cut of its values into 8 columns
    # gives a number at some of the temperatures, and that number is wrong.
    texts = ["6.27+08", *(f"{digit}.00-01" for digit in range(1, 10)), "1.00+00", "0.00+00"]
    row = "    1    2" + "".join(f"  {text}" for text in texts)
    kelvins = [1000.0 * step for step in range(1, 11)]
    temperatures = " 1.00    3      " + "".join(f" {step}.00+03" for step in range(1, 10)) + " 1.00+04"
    for kelvin in kelvins:
        with pytest.raises(ValueError, match="could not parse any of the 1 collision rows"):
            read_adf04_rows(tmp_path, [row], 2, kelvin, temperatures=temperatures)

    # A row with two file indices of 5 digits also gives two file indices in the fixed columns of
    # the specification. Its A-value is complete only in the 5-column layout.
    pairs = [(10012, 10001), (10023, 10002), (10034, 10003)]
    rows = [f"{upper:5d}{lower:5d} 6.27+08 4.29-01 5.29-01" for upper, lower in pairs]
    dfupsilon, collisiondf, comments = read_adf04_rows(tmp_path, rows, 10050)
    assert collisiondf.select("upper", "lower").rows() == pairs
    assert sorted(upsilon_dict(dfupsilon)) == [(lower - 1, upper - 1) for upper, lower in pairs]
    assert five_column_line in comments
    assert other_layout_line not in comments


def test_read_adf04_skips_the_rows_of_a_different_process(tmp_path):
    """The first field of a row shows a different process or a comment, also if it is not in column 1."""
    rows = [
        "   2   1 6.27+08 4.29-01 5.29-01",
        " P  2   1 1.00-10 1.00-10 1.00-10",
        "R  1  +1         3.24-13 3.24-13",
    ]
    flog = io.StringIO()
    upsilons = upsilon_dict(readadasdata.read_adf04(write_hydrogen_adf04(tmp_path, rows), flog, 5000.0, 1, 1)[2])
    assert upsilons == {(0, 1): pytest.approx(0.429)}
    assert "The reader skipped 2 collision rows that are not an electron impact excitation." in flog.getvalue()
    assert "could not parse" not in flog.getvalue()


def test_read_adf04_keeps_the_first_upsilon_of_a_pair(tmp_path):
    """A second row of a level pair, also in the opposite order, gives a log line and no new value."""
    rows = ["   2   1 6.27+08 4.29-01 5.29-01", "   1   2 6.27+08 3.00-01 3.00-01", "   2   1 6.27+08 2.00-01 2.00-01"]
    flog = io.StringIO()
    upsilons = upsilon_dict(readadasdata.read_adf04(write_hydrogen_adf04(tmp_path, rows), flog, 5000.0, 1, 1)[2])
    assert upsilons == {(0, 1): pytest.approx(0.429)}
    assert "2 collision rows of 1_1.adf04 repeat the level pair of an earlier row" in flog.getvalue()
    assert "The first repeat has the file indices 2 -> 1." in flog.getvalue()
    # the reader parsed each repeated row, so it does not count them as unreadable rows
    assert "could not parse" not in flog.getvalue()


def test_read_adf04_stops_at_a_collision_pair_outside_the_levels(tmp_path):
    """The error names the first collision pair that is outside the levels."""
    rows = ["   2   1 6.27+08 4.29-01 5.29-01", "   3   1 6.27+08 4.29-01 5.29-01", "   2   2 6.27+08 4.29-01 5.29-01"]
    with pytest.raises(ValueError, match=r"collision strength file indices 1, 3 in .* are outside the file's 2 levels"):
        read_hydrogen_adf04(tmp_path, rows)


def test_read_adf04_stops_at_a_collision_pair_with_two_equal_file_indices(tmp_path):
    """A collision row from a level to itself gets its own message, and not the message for a level outside the file."""
    rows = ["   2   1 6.27+08 4.29-01 5.29-01", "   2   2 6.27+08 4.29-01 5.29-01"]
    with pytest.raises(ValueError, match=r"collision strength in .* has the same file index 2 for the two levels"):
        read_hydrogen_adf04(tmp_path, rows)


def test_read_adf04_returns_only_the_rows_that_it_can_parse(tmp_path):
    """The caller makes a transition from each returned row, so a row with values in the wrong columns must not be there."""
    rows = [
        "   2   1 1.00+08 5.00-01 5.00-01",
        "   2   1 1.234+05 1.000-01 2.000-01",  # 9 columns for each value: the A-value reads as 1.234
        "   3   1 6.27+08 4.29-01",  # no upsilon at the second temperature
    ]
    levels = (*hydrogen_levels, "    3 3S                 (2)0( 0.5)    97492.")
    flog = io.StringIO()
    filepath = write_hydrogen_adf04(tmp_path, rows, levels=levels)
    _, _, dfupsilon, collisiondf = readadasdata.read_adf04(filepath, flog, 1e6, 1, 1)
    assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(0.5)}
    assert collisiondf.columns == ["upper", "lower", "avalue", "upsilon"]
    assert collisiondf["avalue"].to_list() == [1e8, 6.27e8]
    assert "The reader skipped 1 collision rows that it could not parse." in flog.getvalue()
    assert "1 collision rows have no value at the selected temperature." in flog.getvalue()
    assert "WARNING" not in flog.getvalue()


def test_read_adf04_keeps_the_radiative_rate_of_a_row_with_an_overflow_field(tmp_path):
    """A field of asterisks at one temperature must not remove the radiative line of its row.

    The row 1 -> 3 of the Sr I sample has A = 46600 /s. The copy has asterisks in its field at
    1000 K only. The line must be the same at 1000 K and at 2000 K, and the collision strength
    at 2000 K must still reach the caller.
    """
    with xopen(readadasdata.adaspath / "38_1.adf04.zst", "rt", encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    rowindex = next(index for index, line in enumerate(lines) if line.startswith("   3   1 4.66+04 7.74-01 9.26-01"))
    lines[rowindex] = lines[rowindex].replace(" 7.74-01", "********", 1)
    filepath = tmp_path / "38_1.adf04"
    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    radiative_lines = {}
    upsilons = {}
    logs = {}
    for temperature in (1000.0, 2000.0):
        flog = io.StringIO()
        _, energylevels, dfupsilon, collisiondf = readadasdata.read_adf04(filepath, flog, temperature, 38, 1)
        dftransitions = readadasdata.adas_transitions_frame(len(energylevels), collisiondf, filepath)
        radiative_lines[temperature] = dftransitions.filter(lowerlevel=0, upperlevel=2).rows()
        upsilons[temperature] = upsilon_dict(dfupsilon).get((0, 2))
        logs[temperature] = flog.getvalue()

    assert radiative_lines[1000.0] == radiative_lines[2000.0] == [(0, 2, 4.66e4)]
    assert upsilons[1000.0] is None
    assert upsilons[2000.0] == pytest.approx(0.926)
    assert (
        "WARNING: 1 collision rows have asterisks in place of the value at the selected temperature, so they give"
        " no collision strength. The first has the file indices 1 -> 3." in logs[1000.0]
    )
    assert "asterisks" not in logs[2000.0]
    assert "could not parse" not in logs[1000.0]


def test_read_adf04_reports_a_row_with_asterisks_in_place_of_the_a_value(tmp_path):
    """A row with asterisks in its A-value field gives no radiative line, and the log must say so.

    The row 1 -> 3 of the Sr I sample has A = 46600 /s. The message must also come if the field
    at the selected temperature has asterisks.
    """
    with xopen(readadasdata.adaspath / "38_1.adf04.zst", "rt", encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    rowindex = next(index for index, line in enumerate(lines) if line.startswith("   3   1 4.66+04 7.74-01 9.26-01"))
    message = (
        "WARNING: 1 collision rows have asterisks in place of the A-value, so they give no radiative line."
        " The first has the file indices 1 -> 3."
    )
    for row, upsilon in (
        (lines[rowindex].replace(" 4.66+04", "********", 1), 0.774),
        (lines[rowindex].replace(" 4.66+04", "********", 1).replace(" 7.74-01", "********", 1), None),
    ):
        filepath = tmp_path / "38_1.adf04"
        filepath.write_text("\n".join([*lines[:rowindex], row, *lines[rowindex + 1 :]]) + "\n", encoding="utf-8")
        flog = io.StringIO()
        _, energylevels, dfupsilon, collisiondf = readadasdata.read_adf04(filepath, flog, 1000.0, 38, 1)
        dftransitions = readadasdata.adas_transitions_frame(len(energylevels), collisiondf, filepath)
        # the caller makes a line only from a row with an A-value
        assert dftransitions.filter(lowerlevel=0, upperlevel=2).rows() == [(0, 2, None)]
        assert upsilon_dict(dfupsilon).get((0, 2)) == (pytest.approx(upsilon) if upsilon is not None else None)
        assert message in flog.getvalue()
        assert "could not parse" not in flog.getvalue()


def test_read_adf04_says_if_each_row_has_asterisks_at_the_selected_temperature(tmp_path):
    """If asterisks leave no collision strength at all, the log has the same warning as for short rows."""
    filepath = write_hydrogen_adf04(tmp_path, ["   2   1 6.27+08********"])
    flog = io.StringIO()
    _, _, dfupsilon, collisiondf = readadasdata.read_adf04(filepath, flog, 5000.0, 1, 1)
    assert dfupsilon.is_empty()
    assert collisiondf.rows() == [(2, 1, 6.27e8, None)]
    assert (
        "WARNING: no collision row has an upsilon at the selected temperature. 1 collision rows have asterisks"
        in flog.getvalue()
    )
    assert flog.getvalue().count("no collision row has an upsilon") == 1


def test_read_adf04_stops_if_no_collision_row_is_readable(tmp_path):
    """Rows that are not in the fixed columns give no value. The ion must not lose each transition silently."""
    for row in ("   1    2  6.27+08  4.29-01  5.29-01", "\t  2   1 6.27+08 4.29-01 5.29-01"):
        with pytest.raises(ValueError, match="could not parse any of the 1 collision rows"):
            read_hydrogen_adf04(tmp_path, [row])

    # A row that stops before the selected temperature is readable, so the reader does not stop. It gives a warning.
    rows = ["   2   1 6.27+08 4.29-01", "   1    2  6.27+08  4.29-01  5.29-01"]
    filepath = write_hydrogen_adf04(tmp_path, rows)
    assert upsilon_dict(readadasdata.read_adf04(filepath, io.StringIO(), 5000.0, 1, 1)[2]) == {
        (0, 1): pytest.approx(0.429)
    }
    flog = io.StringIO()
    assert upsilon_dict(readadasdata.read_adf04(filepath, flog, 1e6, 1, 1)[2]) == {}
    assert "WARNING: no collision row has an upsilon at the selected temperature" in flog.getvalue()


def test_adas_transitions_frame_rejects_equal_file_indices():
    """A transition from a level to itself stops the run in the reader, and the message names the file."""
    pairs = pl.DataFrame({"upper": [2, 2], "lower": [1, 2], "avalue": [1e8, 1e8]})
    with pytest.raises(ValueError, match=r"x\.adf04 has the same file index 2"):
        readadasdata.adas_transitions_frame(2, pairs, "x.adf04")


def test_adas_transitions_frame_names_the_first_bad_row():
    """The error names the first bad row, and a pair outside the levels gives its own message."""
    pairs = pl.DataFrame({"upper": [2, 3, 2], "lower": [1, 2, 2], "avalue": [1e8, 1e8, 1e8]})
    with pytest.raises(ValueError, match=r"transition file indices 2, 3 in x\.adf04 are outside the file's 2 levels"):
        readadasdata.adas_transitions_frame(2, pairs, "x.adf04")


def test_adas_transitions_frame_gives_zero_based_level_ids_with_the_lower_level_first():
    """The file indices start at 1, and a file can give the upper level first."""
    pairs = pl.DataFrame({"upper": [2, 1], "lower": [1, 3], "avalue": [1e8, 2e8]})
    result = readadasdata.adas_transitions_frame(3, pairs, "x.adf04")
    assert result.rows() == [(0, 1, 1e8), (0, 2, 2e8)]
    assert result.schema == empty_transitions_schema


def test_standardise_config():
    """The reader converts an Eissner configuration, and it writes standard notation in lower case."""
    standardise = readadasdata._standardise_config  # ruff: ignore[private-member-access]
    assert standardise(" 522563524565 ", eissner_order="AUTOSTRUCTURE") == "2s22p63s23p6"
    assert standardise("522563524565606", eissner_order="AUTOSTRUCTURE") == "2s22p63s23p63d10"
    assert standardise("51151A", eissner_order="specification") == "1s15s1"
    # a label in a file with Eissner notation keeps its text
    assert standardise("2P", eissner_order="AUTOSTRUCTURE") == "2p"
    for config, expected in (
        ("3P6 3DA", "3p6 3d10"),
        ("3D54P", "3d54p"),
        ("4FA(3H)", "4f10(3H)"),
        ("3S2  3DA (4F)", "3s2  3d10 (4F)"),
        ("2P", "2p"),
        ("3S2 3P6 3D6 4S 4P", "3s2 3p6 3d6 4s 4p"),
        ("5s2", "5s2"),
        ("4P65S2(1S)", "4p65s2(1S)"),
        # the text after a parent term gets the same steps as the text before it
        ("3D6(5D)4DA", "3d6(5D)4d10"),
        ("(5D)4S", "(5D)4s"),
        # the column has 18 characters, so a term can have no closing parenthesis. A term can hold a term.
        ("3P63D5(4P)4S(5P", "3p63d5(4P)4s(5P"),
        ("3D6(5D", "3d6(5D"),
        ("((3P)4D)5S", "((3P)4D)5s"),
        # in a file with standard notation, a label that is also a valid Eissner configuration stays as it is
        ("21", "21"),
    ):
        assert standardise(config, eissner_order=None) == expected


def test_eissner_order_of_file():
    """The notation and the order of the shell characters are properties of the file, not of one level."""
    order_of_file = readadasdata._eissner_order_of_file  # ruff: ignore[private-member-access]
    flog = io.StringIO()
    # each level is its configuration and its total L
    assert order_of_file([("522563524565", 0), ("522563524555516", 1), ("21", 0)], "x.adf04", flog) == "AUTOSTRUCTURE"
    assert order_of_file([("3S2 3P6 3D6", 2), ("21", 0), ("3S2 3P6 3D5 4P1", 1)], "x.adf04", flog) is None
    assert order_of_file([("4p65s2(1S)", 0), ("5s2", 0), ("3D54P", 1), ("2P", 1)], "x.adf04", flog) is None
    assert order_of_file([], "x.adf04", flog) is None
    assert "WARNING" not in flog.getvalue()

    # 1s 4f has L = 3 and 1s 5s has L = 0, so the total L shows which shell "A" is
    assert order_of_file([("521", 0), ("51151A", 3), ("51151B", 0)], "x.adf04", flog) == "AUTOSTRUCTURE"
    assert order_of_file([("521", 0), ("51151A", 0), ("511510", 3)], "x.adf04", flog) == "specification"
    assert "1 of 3 levels agree with the AUTOSTRUCTURE order, 3 of 3 levels agree with the specification order" in (
        flog.getvalue()
    )

    # one level with a wrong L in the file does not stop the run
    flog = io.StringIO()
    levels = [("521", 0), ("51151A", 3), ("51151B", 0), ("51151B", 4)]
    assert order_of_file(levels, "x.adf04", flog) == "AUTOSTRUCTURE"
    assert "WARNING: The shells of 1 levels cannot give their total L." in flog.getvalue()

    # a blank field has no notation, so it does not count in the decision
    assert order_of_file([("521", 0), ("", 0), ("", 0)], "x.adf04", io.StringIO()) == "AUTOSTRUCTURE"
    # a blank field or a label is not a defective Eissner configuration
    flog = io.StringIO()
    assert order_of_file([("521", 0), ("51151A", 3), ("", 0)], "x.adf04", flog) == "AUTOSTRUCTURE"
    assert "WARNING: 1 levels have no Eissner configuration, for example ''." in flog.getvalue()

    # The digits of a defective Eissner configuration must not become the name of a level. "591" is 1s9.
    with pytest.raises(ValueError, match="cannot read the configuration '591'"):
        order_of_file([("521", 0), ("51151A", 3), ("591", 0)], "x.adf04", io.StringIO())


def test_read_adf04_uses_the_shell_order_of_the_file(tmp_path):
    """A file that follows the order of the specification (0=4f, A=5s) gets the level names of that order."""
    levels = [
        "    1 521                (1)0( 0.0)        0.",
        "    2 51151A             (1)0( 0.0)    82303.",
        "    3 511510             (1)3( 3.0)    92303.",
    ]
    filepath = write_hydrogen_adf04(tmp_path, ["   2   1 6.27+08 4.29-01 5.29-01"], levels=levels)
    energylevels = readadasdata.read_adf04(filepath, io.StringIO(), 5000.0, 1, 1)[1]
    assert [level.levelname.split("_")[0] for level in energylevels] == ["1s2", "1s15s1", "1s14f1"]


def test_parse_ion_handlers_accepts_a_renamed_handler():
    """A file from before a handler rename still names the old handler, so the parser must map it."""
    from artisatomic.iondata import handlers
    from artisatomic.ionhandlers import parse_ion_handlers
    from artisatomic.ionhandlers import renamed_handlers

    assert parse_ion_handlers([[38, [[1, "qub_data"]]]]) == [(38, [(1, "adas")])]
    # the ion stage gives the new name of the old cobalt handler
    old_cobalt = [[27, [[1, "qub_cobalt"], [2, "qub_cobalt"], [3, "qub_cobalt"], [4, "qub_cobalt"]]]]
    assert parse_ion_handlers(old_cobalt) == [(27, [(1, "cmfgen"), (2, "cmfgen_qubphixs"), (3, "adas"), (4, "adas")])]
    # a current name passes through unchanged
    assert parse_ion_handlers([[27, [[2, "cmfgen_qubphixs"]]]]) == [(27, [(2, "cmfgen_qubphixs")])]
    # every alias must point at a handler that read_ion_data() can dispatch
    assert {newname for newnames in renamed_handlers.values() for newname in newnames.values()} <= set(handlers)


def test_read_adas_sr1():
    """Sr I is a complete adf04 file: the collision block ends with a "-1" row and a comment block."""
    flog = io.StringIO()
    ionization_energy_ev, energylevels, transitions, dfupsilon = readadasdata.read_adas_levels_and_transitions(
        38, 1, flog, argparse.Namespace(electrontemperature=5000.0)
    )
    assert abs(ionization_energy_ev - 5.694867) < 1e-5
    assert len(energylevels) == 57
    # the file holds 1596 collision rows between the temperature header and the "-1" row
    assert len(dfupsilon) == 1596
    assert len(transitions) == 1372
    assert energylevels[0].levelname.startswith("4p65s2")


def test_read_adas_ls_resolved_file_gives_no_j():
    """In an LS-resolved adf04 file, XJ is (g - 1) / 2 of the term and not a J value.

    The committed Ca III file names its first excited term 3Po with XJ = 4. A 3P term cannot have
    J = 4. A J from that field would therefore break the delta J rule for LS-allowed lines.
    """
    flog = io.StringIO()
    _, energylevels, _, _ = readadasdata.read_adas_levels_and_transitions(
        20, 3, flog, argparse.Namespace(electrontemperature=5000.0)
    )
    assert "Each level of the file is an LS term" in flog.getvalue()
    assert energylevels[1].levelname == "2s22p63s23p53d1_3Po_id=2"
    assert energylevels[1].g == 9.0
    assert all(level.j is None for level in energylevels)
    assert energylevels[1].lsterm_l == 1
    assert not any("[" in level.levelname for level in energylevels)

    flog = io.StringIO()
    _, energylevels, _, _ = readadasdata.read_adas_levels_and_transitions(
        38, 1, flog, argparse.Namespace(electrontemperature=5000.0)
    )
    assert "LS term" not in flog.getvalue()
    assert all(level.j is not None for level in energylevels)


def test_read_adf04_singlet_s_and_p_terms_keep_their_j(tmp_path):
    """For a term with S = 0 or L = 0, XJ = (g - 1) / 2 is also the J. Such terms alone cannot show LS coupling."""
    levels = ("    1 1S                 (1)0( 0.0)        0.", "    2 2P                 (1)1( 1.0)    82303.")
    filepath = write_hydrogen_adf04(tmp_path, [], levels=levels)
    _, energylevels, _, _ = readadasdata.read_adf04(filepath, io.StringIO(), 5000.0, 1, 1)
    assert [level.j for level in energylevels] == [0.0, 1.0]
    assert [level.lsterm_l for level in energylevels] == [None, None]


def test_add_level_ids_forbidden_uses_the_rules_of_ls_coupling():
    """A level that is an LS term has no J. E1 in LS coupling has |delta L| <= 1, no L = 0 -> 0, and delta S = 0."""
    from artisatomic.output import log_deltaj_contradictions

    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2, 3],
            "parity": [0, 1, 1, 1],
            "j": [None, None, None, None],
            "lsterm_l": [0, 1, 3, 1],
            "lsterm_twosplusone": [1, 1, 1, 3],
        },
        schema={
            "levelid": pl.Int64,
            "parity": pl.Int64,
            "j": pl.Float64,
            "lsterm_l": pl.Int64,
            "lsterm_twosplusone": pl.Int64,
        },
    )
    # 1S -> 1Po keeps the rules, 1S -> 1Fo has delta L = 3, and 1S -> 3Po has delta S = 1
    dftransitions = pl.DataFrame({"lowerlevel": [0, 0, 0], "upperlevel": [1, 2, 3], "A": [1.0, 1.0, 1.0]})
    result = add_level_ids_forbidden(dflevels, dftransitions)
    assert result["forbidden"].to_list() == [False, True, True]
    assert result["breaksdeltaj"].to_list() == [False, False, False]

    # a strong line wins over the rules, and the warning names the rules of LS coupling
    strong = add_level_ids_forbidden(dflevels, dftransitions.with_columns(A=pl.lit(1.0e8)))
    assert strong["forbidden"].to_list() == [False, False, False]
    flog = io.StringIO()
    log_deltaj_contradictions(flog, strong, "Ca III")
    assert "2 transitions of Ca III break the delta L or delta S rule of LS coupling" in flog.getvalue()
    assert "delta J rule" not in flog.getvalue()

    # the Laporte rule keeps a strong line between two levels of the same parity forbidden
    sameparity = add_level_ids_forbidden(
        dflevels.with_columns(parity=pl.lit(0, dtype=pl.Int64)), dftransitions.with_columns(A=pl.lit(1.0e8))
    )
    assert sameparity["forbidden"].to_list() == [True, True, True]
    flog = io.StringIO()
    log_deltaj_contradictions(flog, sameparity, "Ca III")
    assert "stay permitted" not in flog.getvalue()
    assert "2 transitions of Ca III break the delta L or delta S rule" in flog.getvalue()
    assert "the same parity, so the output writes it as forbidden" in flog.getvalue()


def test_add_level_ids_forbidden_ignores_a_nan_j():
    """Polars orders NaN above each number, so a NaN J must not break the delta J rule."""
    dflevels = pl.DataFrame({"levelid": [0, 1], "parity": [0, 1], "j": [float("nan"), 1.0]})
    dftransitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [0.0]})
    result = add_level_ids_forbidden(dflevels, dftransitions)
    assert result["breaksdeltaj"].to_list() == [False]
    assert result["forbidden"].to_list() == [False]


def test_read_adas_co3_takes_the_nist_ionisation_energy(monkeypatch):
    """The QUB Co III header gives 40.96 eV, but NIST and the CMFGEN data give 33.50 eV."""
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", adf04_sample_path().parent)
    flog = io.StringIO()
    ionization_energy_ev, energylevels, _, _ = readadasdata.read_adas_levels_and_transitions(
        27, 3, flog, argparse.Namespace(electrontemperature=5000.0)
    )
    assert ionization_energy_ev == pytest.approx(33.50)
    assert len(energylevels) == 262
    assert "The NIST table gives an ionisation energy of" in flog.getvalue()


def test_write_adata_level_comment():
    """The level comment is the level's name, with no padding.

    artistools reads the comment as `line.split(maxsplit=4)[4].strip("'")`, which strips quotes but
    not whitespace, so the reported level name would contain any padding written here. The
    writer puts the name as the reader gave it.
    """
    dfhillier = leveltuples_to_pldataframe(
        pl.DataFrame(
            {
                "levelname": ["someion_gs"],
                "g": [9.0],
                "energyabovegsinpercm": [0.0],
                "lambdaangstrom": [911.0],
                "hillierlevelid": [1],
                "parity": [0],
            }
        )
    )
    buf = io.StringIO()
    write_adata(buf, 26, 2, dfhillier, 10.0, [0], io.StringIO())
    hillier_line = buf.getvalue().splitlines()[1]
    assert hillier_line.endswith(" someion_gs")
    assert hillier_line.split(maxsplit=4)[4] == "someion_gs"

    # the writer puts a level name with spaces unchanged, and it reads back as everything after
    # the fourth field
    spacedlevelname = "3Pe index 1 '2s22p2'"
    dfspaced = leveltuples_to_pldataframe(
        pl.DataFrame({"levelname": [spacedlevelname], "energyabovegsinpercm": [0.0], "g": [9.0]})
    )
    buf = io.StringIO()
    write_adata(buf, 8, 1, dfspaced, 13.6, [0], io.StringIO())
    spaced_line = buf.getvalue().splitlines()[1]
    assert spaced_line.endswith(" " + spacedlevelname)
    assert spaced_line.split(maxsplit=4)[4] == spacedlevelname


# the format string that FAC writes one transition row with. The reader cuts its fields.
FAC_TRANSITION_FORMAT = "%6d %2d %6d %2d %13.6E %13.6E %13.6E %13.6E"


def fac_levels_header(code: str, nlev: int) -> list[str]:
    """Return the header of an FAC or cFAC level file, with its blank row and its NLEV row."""
    return [
        f"{code} 1.1.5[60.0.0]",
        "Endian\t= 0",
        "TSess\t= 1693231739",
        "Type\t= 1",
        "Verbose\t= 1",
        "La Z\t=  57.0",
        "NBlocks\t= 1",
        "E0\t= 0, -2.30803280E+05",
        "",
        "NELE\t= 56",
        f"NLEV\t= {nlev}",
        "  ILEV  IBASE    ENERGY       P   VNL   2J",
    ]


def fac_lines_header(code: str, ntrans: int) -> list[str]:
    """Return the header of an FAC or cFAC transition file, with its blank row and its NTRANS row."""
    return [
        f"{code} 1.1.5[60.0.0]",
        "Endian\t= 0",
        "TSess\t= 1693231739",
        "Type\t= 2",
        "Verbose\t= 1",
        "La Z\t=  57.0",
        "NBlocks\t= 1",
        "",
        "NELE\t= 56",
        f"NTRANS\t= {ntrans}",
        "MULTIP\t= -1",
        "GAUGE\t= 2",
        "MODE\t= 1",
    ]


def write_fac_fixture(tmp_path):
    """Write one FAC and one cFAC pair of ascii files, in the fixed-width layout of each code.

    Every field sits at the character positions that the code writes. The transition rows come
    from FAC's own format string, so the fixture cannot put a character where FAC never puts one.
    The header is the header of a real file. The tables carry these cases:

    - an occupation of 1, and an occupation of 10 or more;
    - two levels of one energy;
    - a negative A beside a positive monopole, and a positive A beside a negative monopole;
    - a file index of six digits, in fac_wide.tr.asc.
    """

    def row(width: int, fields: list[tuple[str, int, int]]) -> str:
        chars = [" "] * width
        for text, start, end in fields:
            chars[start:end] = list(f"{text:>{end - start}}")
        return "".join(chars).rstrip()

    # FAC levels: Ilev (0,7) Energy_ev (14,30) P (30,31) 2J (38,43) Configs (76,125)
    faclevels = fac_levels_header("FAC", 3)
    faclevels += [
        row(125, [("0", 0, 7), ("0.0000000000E+00", 14, 30), ("0", 30, 31), ("0", 38, 43), ("4f1.6s1", 76, 84)]),
        row(125, [("1", 0, 7), ("5.0000000000E+00", 14, 30), ("1", 30, 31), ("4", 38, 43), ("4f14.6s2", 76, 85)]),
        # the same energy as the level before it, so the stable sort must keep the file's order
        row(125, [("2", 0, 7), ("5.0000000000E+00", 14, 30), ("0", 30, 31), ("2", 38, 43), ("5d1.6s1", 76, 84)]),
        "",  # FAC writes a blank line after the table
    ]
    (tmp_path / "fac.lev.asc").write_text("\n".join(faclevels) + "\n")

    # FAC transitions: Upper (0,6) Lower (10,16) A (48,61), from FAC_TRANSITION_FORMAT
    factransrows = [
        (1, 4, 0, 4, 1.754126e00, 9.521099e-02, 3.14e07, -2.104985e00),
        # a negative monopole sits beside a positive A, and must stay out of the A column
        (2, 6, 0, 6, 1.628146e00, 7.481372e-03, 1.0e06, -6.124631e-01),
        (2, 2, 1, 4, 1.541308e00, 7.456976e-04, -7.77e04, 1.987342e-01),
    ]
    factrans = fac_lines_header("FAC", len(factransrows))
    factrans += [FAC_TRANSITION_FORMAT % fields for fields in factransrows]
    factrans += [""]
    (tmp_path / "fac.tr.asc").write_text("\n".join(factrans) + "\n")

    # a file index of six digits fills its whole field, so no space separates it from the field
    # on its left. It goes into a file of its own, because the levels file above has three levels
    facwide = fac_lines_header("FAC", 1)
    facwide += [FAC_TRANSITION_FORMAT % (999999, 4, 123456, 4, 1.5e00, 1.0e-02, 1.0e05, 1.0e-01), ""]
    (tmp_path / "fac_wide.tr.asc").write_text("\n".join(facwide) + "\n")

    # cFAC levels: the configuration and a second field share the column at (43,150)
    cfaclevels = fac_levels_header("cFAC", 2)
    cfaclevels += [
        row(
            150,
            [("0", 0, 7), ("0.0000000000E+00", 14, 30), ("0", 30, 31), ("0", 38, 43), ("4f1 6s1   4f+1(3)3", 45, 63)],
        ),
        row(
            150,
            [("1", 0, 7), ("5.0000000000E+00", 14, 30), ("1", 30, 31), ("4", 38, 43), ("4f14 6s2   4f+14(0)0", 45, 65)],
        ),
        "",
    ]
    (tmp_path / "cfac.lev.asc").write_text("\n".join(cfaclevels) + "\n")

    # cFAC transitions: Upper (0,6) Lower (10,16) A (61,75)
    cfactrans = fac_lines_header("cFAC", 1)
    cfactrans += [
        row(89, [("1", 0, 6), ("0", 10, 16), ("3.1400000E+07", 61, 75), ("1.0E-03", 75, 89)]),
        "",
    ]
    (tmp_path / "cfac.tr.asc").write_text("\n".join(cfactrans) + "\n")


def test_readfacdata_parses_the_fac_and_cfac_column_layouts(tmp_path):
    """The reader cuts the same values out of the FAC and the cFAC fixed-width layouts.

    Both layouts give the same level table here, because the two files describe the same ion.
    The transition table shows that every field keeps its own window. A negative monopole stays
    out of the A column. A negative A keeps its sign, and a six-digit file index stays whole.
    """
    write_fac_fixture(tmp_path)

    # "6s1" loses its occupation of 1, "4f14" and "6s2" keep theirs, and a dot becomes a space
    expected_levels = {
        "fac": [(0, "4f 6s", 0, 1, 0.0), (1, "4f14 6s2", 1, 5, 5.0), (2, "5d 6s", 0, 3, 5.0)],
        "cfac": [(0, "4f 6s", 0, 1, 0.0), (1, "4f14 6s2", 1, 5, 5.0)],
    }
    for name, expected in expected_levels.items():
        dflevels = readfacdata.GetLevels(tmp_path / f"{name}.lev.asc")
        # the whole table, so a parse that drops or adds a level fails here
        assert list(dflevels.select("Ilev", "Config", "P", "g", "Energy_ev").iter_rows()) == expected, name
        assert dflevels["energypercm"].to_list() == [energy / hc_in_ev_cm for _, _, _, _, energy in expected], name

    dflines = readfacdata.GetLines(tmp_path / "fac.tr.asc")
    assert list(dflines.select("Upper", "Lower", "A").iter_rows()) == [
        (1, 0, 3.14e7),
        (2, 0, 1.0e6),  # the negative monopole beside it stays out of the A column
        (2, 1, -7.77e4),  # a negative A keeps its sign
    ]

    # a file index of six digits touches the field on its left, and must still parse
    assert list(readfacdata.GetLines(tmp_path / "fac_wide.tr.asc").select("Upper", "Lower", "A").iter_rows()) == [
        (999999, 123456, 1.0e5)
    ]

    assert list(readfacdata.GetLines(tmp_path / "cfac.tr.asc").select("Upper", "Lower", "A").iter_rows()) == [
        (1, 0, 3.14e7)
    ]

    # a file that neither code wrote must not parse as either of them
    (tmp_path / "other.lev.asc").write_text("SOMETHINGELSE 1.0\n" + "\n".join(f"h{i}" for i in range(1, 12)) + "\n")
    with pytest.raises(ValueError, match="names neither FAC nor cFAC"):
        readfacdata.GetLevels(tmp_path / "other.lev.asc")


def test_readfacdata_stops_on_a_file_that_holds_fewer_rows_than_its_header_declares(tmp_path):
    """A copy of a shared-drive file can stop between two rows, which every other check accepts.

    FAC writes the row count in the header, as NLEV or NTRANS. The reader compares it with the
    count of rows that it read. Without the comparison, the ion goes to the output with a part of
    its levels or its transitions and no message.
    """
    write_fac_fixture(tmp_path)

    # the same tables, with a header that declares many more rows than the file holds
    for name, key, declared in (("fac.lev", "NLEV", 3), ("fac.tr", "NTRANS", 3)):
        text = (tmp_path / f"{name}.asc").read_text()
        (tmp_path / f"short_{name}.asc").write_text(text.replace(f"{key}\t= {declared}", f"{key}\t= 1200"))

    with pytest.raises(ValueError, match="declares NLEV = 1200 but holds 3 rows"):
        readfacdata.GetLevels(tmp_path / "short_fac.lev.asc")

    with pytest.raises(ValueError, match="declares NTRANS = 1200 but holds 3 rows"):
        readfacdata.GetLines(tmp_path / "short_fac.tr.asc")

    # a header with no count at all means that the file stopped inside its own header
    noheader = (tmp_path / "fac.lev.asc").read_text().replace("NLEV\t= 3", "NOTNLEV\t= 3")
    (tmp_path / "nocount.lev.asc").write_text(noheader)
    with pytest.raises(ValueError, match="no NLEV line"):
        readfacdata.GetLevels(tmp_path / "nocount.lev.asc")


def test_readfacdata_maps_file_indices_to_energy_sorted_ids(tmp_path):
    """The FAC levels sort by energy, and the transitions still name their levels by the file's Ilev.

    The map that read_levels_data() returns carries the transitions onto the sorted ids. The sort
    is stable, so two levels of one energy keep the order of the file.
    """
    write_fac_fixture(tmp_path)
    dflevels = readfacdata.GetLevels(tmp_path / "fac.lev.asc")

    energy_levels, levelid_of_fileindex = readfacdata.read_levels_data(dflevels)

    assert [level.levelname for level in energy_levels] == [
        "4f 6s Ilev=0",
        "4f14 6s2 Ilev=1",
        "5d 6s Ilev=2",
    ]
    assert levelid_of_fileindex == {0: 0, 1: 1, 2: 2}

    dflines = readfacdata.GetLines(tmp_path / "fac.tr.asc")
    transitions = readfacdata.read_lines_data(dflines, levelid_of_fileindex)
    assert transitions.rows() == [
        (0, 1, 3.14e7),
        (0, 2, 1.0e6),
        (1, 2, -7.77e4),
    ]

    # a level above the ionisation energy leaves the level list, so its transitions go too
    flog = io.StringIO()
    dfkeptlines = drop_transitions_of_levels(dflines, "Lower", "Upper", {2}, "The FAC transitions file", flog)
    transitions = readfacdata.read_lines_data(dfkeptlines, levelid_of_fileindex)
    assert transitions.select("lowerlevel", "upperlevel").rows() == [(0, 1)]
    assert "skipped 2 transitions" in flog.getvalue()

    # a transition that names an Ilev the levels file does not have means the two files disagree
    with pytest.raises(ValueError, match="names file index 99"):
        readfacdata.read_lines_data(dflines.with_columns(pl.col("Upper").replace(1, 99)), levelid_of_fileindex)


def test_readfacdata_warns_on_an_ion_whose_transitions_are_all_above_the_ionisation_energy(tmp_path, monkeypatch):
    """66DyIII_calib skips every one of its 1873047 transitions, and writes an ion with none.

    The writer accepts an ion with no transition, so the reader writes a warning and continues.
    readlisbondata gives the same warning for the same case.
    """

    def levelrow(ilev: int, energy_ev: float, twoj: int) -> str:
        chars = [" "] * 125
        for text, start, end in (
            (str(ilev), 0, 7),
            (f"{energy_ev:.10E}", 14, 30),
            ("0", 30, 31),
            (str(twoj), 38, 43),
            ("5d1", 76, 79),
        ):
            chars[start:end] = list(f"{text:>{end - start}}")
        return "".join(chars).rstrip()

    # La II ionises at 11.18 eV, so the third level is above the ionisation energy
    iondir = tmp_path / "OptimizedFAC_lanthanides_calibrated" / "57LaII_calib"
    iondir.mkdir(parents=True)
    levels = fac_levels_header("FAC", 3)
    levels += [levelrow(0, 0.0, 0), levelrow(1, 5.0, 2), levelrow(2, 50.0, 4), ""]
    (iondir / "57LaII_calib.lev.asc").write_text("\n".join(levels) + "\n")

    # every transition names the level above the ionisation energy, so every one goes
    transitionrows = [
        (2, 4, 0, 0, 5.0e01, 1.0e-02, 1.0e05, 1.0e-01),
        (2, 4, 1, 2, 4.5e01, 1.0e-02, 2.0e05, 1.0e-01),
    ]
    lines = fac_lines_header("FAC", len(transitionrows))
    lines += [FAC_TRANSITION_FORMAT % fields for fields in transitionrows]
    lines += [""]
    (iondir / "57LaII_calib.tr.asc").write_text("\n".join(lines) + "\n")

    monkeypatch.setenv("ARTISATOMIC_FAC_PATH", str(tmp_path))
    flog = io.StringIO()
    _, energy_levels, transitions = readfacdata.read_levels_and_transitions(57, 2, flog)

    # the ion keeps its bound levels and goes to the output with no line
    assert len(energy_levels) == 2
    assert transitions.is_empty()
    assert "The reader skipped all 2 transitions" in flog.getvalue()
    assert "The reader dropped 1 level above the ionisation energy." in flog.getvalue()


def test_readfacdata_stops_on_an_ion_whose_levels_are_all_above_the_ionisation_energy(tmp_path, monkeypatch):
    """An ion with no bound level stops the run, as it does for the Lisbon reader.

    The two readers share split_levels_above_ionization(), which owns the check. Such an ion
    would go to the output with no level and no line.
    """

    def levelrow(ilev: int, energy_ev: float, twoj: int) -> str:
        chars = [" "] * 125
        for text, start, end in (
            (str(ilev), 0, 7),
            (f"{energy_ev:.10E}", 14, 30),
            ("0", 30, 31),
            (str(twoj), 38, 43),
            ("5d1", 76, 79),
        ):
            chars[start:end] = list(f"{text:>{end - start}}")
        return "".join(chars).rstrip()

    # La II ionises at 11.18 eV, so both levels are above the ionisation energy
    iondir = tmp_path / "OptimizedFAC_lanthanides_calibrated" / "57LaII_calib"
    iondir.mkdir(parents=True)
    levels = fac_levels_header("FAC", 2)
    levels += [levelrow(0, 50.0, 0), levelrow(1, 60.0, 2), ""]
    (iondir / "57LaII_calib.lev.asc").write_text("\n".join(levels) + "\n")

    monkeypatch.setenv("ARTISATOMIC_FAC_PATH", str(tmp_path))
    with pytest.raises(ValueError, match="Every one of the 2 levels"):
        readfacdata.read_levels_and_transitions(57, 2, io.StringIO())


def test_path_for_log_renders_a_path_relative_to_a_directory():
    """A log file must name a data file the same way on every machine, so no path is absolute.

    The default directory is the repository root. A reader that passes its own data folder gets a
    shorter path, and a path outside that folder still falls back to the repository root.
    """
    from artisatomic.base import path_for_log
    from artisatomic.readhillierdata import hillier_datadir

    oscfile = hillier_datadir / "atomic_21jun23" / "COB" / "II" / "19apr23" / "osc_data"

    # the CMFGEN reader names its files relative to its own data folder
    assert path_for_log(oscfile, relative_to=hillier_datadir) == "atomic_21jun23/COB/II/19apr23/osc_data"

    # with no folder given, the same file is relative to the repository root
    assert path_for_log(oscfile) == "atomic-data-hillier/atomic_21jun23/COB/II/19apr23/osc_data"

    # a file outside the given folder falls back to the repository root
    kuruczfile = PYDIR / ".." / "atomic-data-kurucz" / "gfall.dat"
    assert path_for_log(kuruczfile, relative_to=hillier_datadir) == "atomic-data-kurucz/gfall.dat"

    # a path outside the repository comes back unchanged, because no base fits it
    assert path_for_log("/nonexistent/elsewhere/osc_data") == "/nonexistent/elsewhere/osc_data"


def test_path_for_log_keeps_a_symlinked_data_folder_short(tmp_path):
    """A data folder is often a symbolic link to another disk, and the log path must stay short.

    The CMFGEN data is hundreds of megabytes, so a checkout often links it to another disk. A
    comparison that follows the link puts the target outside every base, and the log then holds
    the absolute path of that disk.
    """
    from artisatomic.base import path_for_log

    datadir = tmp_path / "repo" / "atomic-data-hillier"
    external = tmp_path / "external" / "atomic_21jun23"
    (external / "COB" / "II").mkdir(parents=True)
    (external / "COB" / "II" / "osc_data").touch()
    datadir.mkdir(parents=True)
    (datadir / "atomic_21jun23").symlink_to(external)

    oscfile = datadir / "atomic_21jun23" / "COB" / "II" / "osc_data"
    assert oscfile.is_file()  # the link resolves, so the reader can open it

    assert path_for_log(oscfile, relative_to=datadir) == "atomic_21jun23/COB/II/osc_data"

    # the same holds when the data folder itself is the link
    linkeddatadir = tmp_path / "repo" / "linked-data"
    linkeddatadir.symlink_to(tmp_path / "external")
    assert path_for_log(linkeddatadir / "atomic_21jun23" / "COB", relative_to=linkeddatadir) == "atomic_21jun23/COB"


def test_scan_file_lines_reads_each_compressed_form(tmp_path):
    """Every compression form of a file gives the same lines, and skip_lines drops the header."""
    from xopen import xopen

    text = "first\nsecond\n\nfourth\n"
    plainpath = tmp_path / "lines.txt"
    plainpath.write_text(text)
    for suffix in (".gz", ".xz", ".zst"):
        with xopen(f"{plainpath}{suffix}", "wt", encoding="utf-8") as fout:
            fout.write(text)

    # polars reads a plain, a gzip and a zstd file itself, and xopen decompresses the xz form
    for suffix in ("", ".gz", ".xz", ".zst"):
        lines = scan_file_lines(f"{plainpath}{suffix}").collect()["line"].to_list()
        assert lines == ["first", "second", None, "fourth"], suffix
        assert scan_file_lines(f"{plainpath}{suffix}", skip_lines=2).collect()["line"].to_list() == [None, "fourth"]

    # the caller names the plain file, so a name with no file of any form is an error
    with pytest.raises(FileNotFoundError):
        scan_file_lines(tmp_path / "notafile.txt")


def test_rewrite_file_as_utf8_converts_an_iso_8859_1_file(tmp_path):
    """rewrite_file_as_utf8() converts a CMFGEN iso-8859-1 file to utf-8, and leaves a utf-8 file unchanged."""
    text = "Reference: Galav\u00eds M.E. 1998\nsecond line\n"
    filepath = tmp_path / "osc_data"
    filepath.write_bytes(text.encode("iso-8859-1"))

    assert rewrite_file_as_utf8(filepath)
    assert filepath.read_bytes() == text.encode("utf-8")
    assert filepath.read_text(encoding="utf-8") == text

    # the file is utf-8 now, so a second call has nothing to do and says so
    assert not rewrite_file_as_utf8(filepath)
    assert filepath.read_bytes() == text.encode("utf-8")


@pytest.mark.parametrize(
    ("extension", "tool", "magic"),
    [
        ("", None, b"Reference"),
        (".gz", "gzip", b"\x1f\x8b"),
        (".xz", "xz", b"\xfd7zXZ"),
        (".zst", "zstd", b"\x28\xb5\x2f\xfd"),
    ],
)
def test_rewrite_file_as_utf8_gives_a_command_that_keeps_the_compression(tmp_path, monkeypatch, extension, tool, magic):
    """If the rewrite fails, the command of the error message must give utf-8 text in the same compression format.

    A plain iconv on a compressed file converts the bytes of the archive and replaces the archive.
    The test gives the command to sh, which has no pipefail option on some systems.
    """
    import shutil
    import subprocess  # ruff: ignore[suspicious-subprocess-import]  # the test runs the command of the message

    shpath = shutil.which("sh")
    tools = ["bash", "iconv", *([tool] if tool else [])]
    if shpath is None or any(shutil.which(name) is None for name in tools):
        pytest.skip("the test needs sh, bash, iconv and the compression tool")
    text = "Reference: Galav\u00eds M.E. 1998\nsecond line\n"
    # a space and a quote in the folder name, which the command must quote
    folder = tmp_path / "data folder's"
    folder.mkdir()
    filepath = folder / f"osc_data{extension}"
    with xopen(filepath, "wb") as fout:
        fout.write(text.encode("iso-8859-1"))
    originalbytes = filepath.read_bytes()

    def fail_replace(_self: Path, _target: Path) -> t.NoReturn:
        msg = "Read-only file system"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(RuntimeError, match="Convert the file by hand") as error:
            rewrite_file_as_utf8(folder / "osc_data")
    # the failed rewrite leaves the data file as it was, and no temporary file
    assert filepath.read_bytes() == originalbytes
    assert [path.name for path in folder.iterdir()] == [filepath.name]

    command = str(error.value).splitlines()[-1].strip()
    subprocess.run([shpath, "-c", command], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    assert [path.name for path in folder.iterdir()] == [filepath.name]
    assert filepath.read_bytes().startswith(magic)
    with xopen(filepath, "rb") as fin:
        assert fin.read() == text.encode("utf-8")
    assert not rewrite_file_as_utf8(folder / "osc_data")


def test_parse_transition_lines_reads_both_layouts():
    """parse_transition_lines() reads a CMFGEN oscillator table with or without the last two columns."""
    withbars = "3d6_a6De[9/2]           -3d6_a4De[7/2]      1.693E-08   2.090D-03   2.599E+05     1-   2   |    |    |"
    withid = "3d6_a6De[9/2]           -3d6_a4De[7/2]      1.693E-08   2.090E-03   2.599E+05     1-   2       7"
    dftransitions = rhd.parse_transition_lines(
        pl.LazyFrame({"line": [withbars, withid]}), Path("test_osc"), io.StringIO()
    )

    assert dftransitions.height == 2
    assert dftransitions["namefrom"].to_list() == ["3d6_a6De[9/2]"] * 2
    assert dftransitions["nameto"].to_list() == ["3d6_a4De[7/2]"] * 2
    # the files write an exponent as D as well as E
    assert dftransitions["A"].to_list() == [2.090e-3, 2.090e-3]
    assert dftransitions["i"].to_list() == [1, 1]
    assert dftransitions["j"].to_list() == [2, 2]
    # the row with no id column gets its position as its id, and the other keeps the file's id
    assert dftransitions["hilliertransitionid"].to_list() == [1, 7]
    assert dftransitions.schema == rhd.hillier_transition_schema


def test_parse_transition_lines_stops_at_a_second_table():
    """The parser reads only the first table, and a table with no line at all gives an empty frame."""
    transition = "a-b   1.0E-01   2.0E-01   3.0E+03     1-   2       1"
    lines = [transition, "   Oscillator strengths for Fe2", transition]

    assert rhd.parse_transition_lines(pl.LazyFrame({"line": lines}), Path("test_osc"), io.StringIO()).height == 1
    # a file that ends at the table title leaves no line to read
    emptyframe = pl.LazyFrame({"line": []}, schema={"line": pl.String})
    assert rhd.parse_transition_lines(emptyframe, Path("test_osc"), io.StringIO()).height == 0


def test_parse_gfall_collapses_label_whitespace(monkeypatch):
    r"""Kurucz labels have fixed-width padding, so the parser must collapse their whitespace runs.

    Expr.replace() swaps whole values that equal a literal. `.replace(r"\s+", " ")` on a label
    column therefore matched nothing, and every run survived into the level names in adata.txt.
    Only `.str.replace_all()` treats the argument as a pattern.
    """
    # the sample, so the answer does not depend on the unpacked corpus or on ARTISATOMIC_TESTMODE
    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", PYDIR / ".." / "atomic-data-kurucz" / "test_sample")
    gfall = readkuruczdata.parse_gfall(str(readkuruczdata.find_gfall(38, 0))).collect()

    labels = pl.concat([gfall["label_lower"], gfall["label_upper"]]).unique().to_list()
    assert labels, "expected some labels for Sr I"
    # no run of two or more spaces survives, and no label keeps padding at either end
    assert not [label for label in labels if "  " in label]
    assert all(label == label.strip() for label in labels)
    # the collapse must join the parts rather than delete the separator ('s4d  1D' -> 's4d 1D')
    assert any(" " in label for label in labels)


def test_get_level_valence_n():
    """Each reader's level names yield the valence electron's principal quantum number."""
    # each handler has its own level-name format and parser
    assert readkuruczdata.get_level_valence_n("s5p  3P,enpercm=14276.381,j=0.0") == 5
    # extendedatoms labels write the first orbital with its n and no count: 5s 11p, not 5s1 1p
    assert readkuruczdata.get_level_valence_n("5s11p 1P,enpercm=44366.42,j=1.0") == 11
    assert readkuruczdata.get_level_valence_n("5s13s 1S,enpercm=44366.42,j=0.0") == 13
    # O I: the prime and the double prime mark the series of the 2D and 2P parents
    assert readkuruczdata.get_level_valence_n("3s' 1D,enpercm=102662.026,j=2.0", 8) == 3
    assert readkuruczdata.get_level_valence_n('3s" 3P,enpercm=113921.391,j=1.0', 8) == 3
    assert readkuruczdata.get_level_valence_n("3d104s 2S,enpercm=0.0,j=0.5") == 4
    assert readtanakajpltdata.get_level_valence_n("2,even,{  4d- 3  4d+ 1  5s+ 1 }") == 5
    # the configuration column glues two orbitals: 4p 5s
    assert (
        readtanakajpltdata.get_level_valence_n("16,odd,3s2_3p6_3d10_4s2_4p5s   3s(2).3p(6).3d(10).4s(2).4p.5s_3P") == 5
    )
    # a two-digit n has one leading space
    assert readtanakajpltdata.get_level_valence_n("6,even,{  6p- 2  6p+ 4 10s+ 1 }") == 10
    # the closed 5s(2).5p(6) shells follow the open 4f shell in the LS term; the configuration
    # column gives the valence orbital
    assert (
        readtanakajpltdata.get_level_valence_n("1,even,4s2_4p6_4f2 4s(2).4p(6).4d(10)1S0_1S.4f(2)3H1_3H.5s(2).5p(6)_3H")
        == 4
    )

    # Th III writes the closed 6s2 6p6 of the core after the open 5f shell. The 6s2 of Gd II is the valence shell.
    assert readtanakajpltdata.get_level_valence_n("34,even,5d10_5f2_6s2_6p6   5d(10).5f(2)3H.6s(2).6p(6)_3H") == 5
    assert readtanakajpltdata.get_level_valence_n("1,odd,4f7_6s2   4f(7)8S.6s(2)_8S") == 6

    # the 2024 Ge-sequence JPLT files append an LS-coupled term string after the configuration
    assert (
        readtanakajpltdata.get_level_valence_n(
            "1,even,3s2_3p6_3d10_4s2_4p2                  3s(2).3p(6).3d(10).4s(2).4p(2)_3P"
        )
        == 4
    )
    # parent terms may follow a shell ("4p(3)4S") or stand as their own segment ("3P2_3P.7p")
    assert readtanakajpltdata.get_level_valence_n("6,odd,3s2_3p6_3d10_4s4p3   3s(2).3p(6).3d(10).4s.4p(3)4S_5S") == 4
    # the valence orbital comes from the configuration column, so a name that gives the LS term
    # alone gives None. No level name of data_v2.1 has that shape
    assert (
        readtanakajpltdata.get_level_valence_n("60,odd,3d(10)1S0.4s(2).4p(6).4d(10)1S0_1S.5s(2).5p(2)3P2_3P.7p_4D")
        is None
    )
    assert readtanakajpltdata.get_level_valence_n("1,even,5d(10).6s(2).6p(6).7s(2)_1S") is None
    assert readfloers25data.get_level_valence_n("4f10") == 4
    assert readfloers25data.get_level_valence_n("4f9.6s") == 6
    assert readfloers25data.get_level_valence_n("5s2.5p5") == 5
    assert readfacdata.get_level_valence_n("4f9 6s1") == 6
    assert readfacdata.get_level_valence_n("4f10") == 4

    # the floers25 and fac level names carry a suffix that makes the name unique, which the parser must ignore
    assert readfloers25data.get_level_valence_n("4f10 J=8 index=0") == 4
    assert readfloers25data.get_level_valence_n("4f9.6s J=15/2 index=137") == 6
    assert readfloers25data.get_level_valence_n("5s2.5p5 J=3/2 index=2") == 5
    assert readfacdata.get_level_valence_n("4f9 6s1 Ilev=42") == 6
    assert readfacdata.get_level_valence_n("4f10 Ilev=0") == 4
    assert readadasdata.get_level_valence_n("3d7_4Fe[9/2]_id=1") == 3
    assert readadasdata.get_level_valence_n("5s2_1Se[0/2]_id=1") == 5
    # the count of the previous orbital and a two-digit n: 5s1 11s1, not 5s11 1s
    assert readadasdata.get_level_valence_n("5s111s1_2Se[1/2]_id=1") == 11
    assert readadasdata.get_level_valence_n("3d24s_2Se[1/2]_id=1") == 4
    # an adf04 label separates its shells with a space, so the last run holds n alone
    assert readadasdata.get_level_valence_n("3S2 3P6 3D6 4S 4P_5D0[8]_id=1") == 4

    # a Kurucz label can end in a parent term and an odd-parity mark after the valence orbital
    assert readkuruczdata.get_level_valence_n("4f3(4I*)6s6p*(3P*) 5I,enpercm=12345.0,j=2.5") == 6
    # a Kurucz label glues the electron count of a shell to the n of the next: s25p is 5s2 5p
    assert readkuruczdata.get_level_valence_n("f36s *5I,enpercm=0.0,j=4.0") == 6
    assert readkuruczdata.get_level_valence_n("s25p 3P,enpercm=14276.381,j=0.0") == 5
    assert readkuruczdata.get_level_valence_n("d25s 4F,enpercm=1.0,j=1.5") == 5
    assert readkuruczdata.get_level_valence_n("31s 2S,enpercm=1.0,j=0.5") == 31
    assert readkuruczdata.get_level_valence_n("f125d 2D,enpercm=1.0,j=1.5") == 5
    assert readkuruczdata.get_level_valence_n("f145d 2D,enpercm=1.0,j=1.5") == 5
    assert readkuruczdata.get_level_valence_n("d105s 2S,enpercm=1.0,j=0.5") == 5
    assert readkuruczdata.get_level_valence_n("s10d 2D,enpercm=1.0,j=1.5") == 10
    assert readkuruczdata.get_level_valence_n("d5p' 3P,enpercm=37292.106,j=0.0") == 5
    # the term can have two words
    assert readkuruczdata.get_level_valence_n("5s5p 3P 2,enpercm=1.0,j=2.0", 38) == 5

    # a name with no readable n gives None, never a guessed n. match_hydrogenic_phixs() then
    # skips the level and logs it. A guess would give a cross section of the wrong size
    assert readkuruczdata.get_level_valence_n(",enpercm=12345.0,j=2.5") is None
    assert readkuruczdata.get_level_valence_n("N(1S)2H 1,enpercm=76765.9,j=4.5") is None
    assert readadasdata.get_level_valence_n("_id=1") is None
    assert readadasdata.get_level_valence_n("(3P)_1Se[0/2]_id=1") is None
    assert readtanakajpltdata.get_level_valence_n("1,even,{  6h+ 1 }") == 6
    assert readtanakajpltdata.get_level_valence_n("1,even,{  h+ 1 }") is None

    # the Floers+25 and FAC names accept any orbital letter, and give None for a bad token
    assert readfloers25data.get_level_valence_n("4f12.6h1 J=5 index=17") == 6
    assert readfacdata.get_level_valence_n("4f12 6h1 Ilev=17") == 6
    assert readfloers25data.get_level_valence_n("4f12.h J=5 index=17") is None
    assert readfloers25data.get_level_valence_n("4f12.66 J=5 index=17") is None


def test_adf04_float_reads_every_exponent_form():
    """adf04 writes 1.23-04 for 1.23e-04, and the reader must not break a sign or an E that is there."""
    lines = pl.DataFrame({"line": ["1.23-04", "4.66+04", "-1.23-04", "1.23E-04", "1.23", "-2.5"]})
    values = lines.select(readadasdata.adf04_float(0, 8)).to_series().to_list()
    assert values == [1.23e-4, 4.66e4, -1.23e-4, 1.23e-4, 1.23, -2.5]


def test_leveltuples_to_pldataframe_empty_list():
    """An ion with no levels gets the columns the writer reads, not an empty frame with only ids."""
    from artisatomic.base import leveltuples_to_pldataframe

    dflevels = leveltuples_to_pldataframe([])
    assert dflevels.height == 0
    assert set(dflevels.columns) >= {"levelid", "levelname", "energyabovegsinpercm", "g", "parity"}


def test_match_hydrogenic_phixs_skips_unreadable_and_out_of_range_n():
    """A level with no readable n, or with n outside the hydrogenic tables, gets no estimate.

    The hydrogenic tables cover n up to max_hyd_gaunt_n (30). A level outside them gave a
    KeyError before.
    """
    rhd.read_hyd_phixsdata()
    assert rhd.max_hyd_gaunt_n == 30

    ionization_energy_ev = 4 * ryd_to_ev
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "energyabovegsinpercm": [0.0, 1000.0, 2000.0],
            "g": [2.0, 2.0, 2.0],
            "levelname": [
                "s1s  1S,enpercm=0.0,j=0.5",  # n=1: gets a table
                "31s 2S,enpercm=1000.0,j=0.5",  # n=31: outside the tables
                "N(1S)2H 1,enpercm=2000.0,j=4.5",  # no readable n
            ],
        }
    )
    args = phixs_args(nlevels_hydrogenic_for_unknown_phixs=100)
    flog = io.StringIO()
    crosssections, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=2,
        energy_levels=dflevels,
        ionization_energy_ev=ionization_energy_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=args,
        flog=flog,
    )

    assert targetfractions == [[(0, 1.0)], [], []]
    assert not np.isnan(thresholds[0])
    assert np.isnan(thresholds[1])
    assert np.isnan(thresholds[2])
    assert crosssections[0][0] > 0.0
    assert np.all(crosssections[1] == 0.0)
    assert np.all(crosssections[2] == 0.0)

    logtext = flog.getvalue()
    assert "n=31" in logtext
    assert "level name 'N(1S)2H 1,enpercm=2000.0,j=4.5' has no principal quantum number" in logtext


def test_readkuruczdata_drops_repeated_lines_but_keeps_distinct_strengths(monkeypatch):
    """A repeated line appears once. Lines with distinct strengths stay separate, even when their level pair is equal."""
    from artisatomic import readkuruczdata

    # use the committed sample, so the answer does not depend on the unpacked corpus
    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", PYDIR / ".." / "atomic-data-kurucz" / "test_sample")

    gfall = readkuruczdata.parse_gfall(str(readkuruczdata.find_gfall(39, 1))).collect()
    levelkey = ["energyabovegsinpercm_lower", "j_lower", "energyabovegsinpercm_upper", "j_upper"]
    # Y II holds one repeat: s5p z3P -> d5d g3D at both 241.7267 and 241.7308 nm
    assert gfall.height - gfall.unique(levelkey).height == 1
    assert gfall.height - gfall.unique([*levelkey, "label_lower", "label_upper"]).height == 1

    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", PYDIR / ".." / "atomic-data-kurucz" / "test_sample")

    _, dflevels, transitions = readkuruczdata.read_levels_and_transitions(39, 2, io.StringIO())

    # the repeat is gone, and no level pair keeps two rows for ARTIS to add up
    assert transitions.height == gfall.height - 1
    assert transitions.group_by(["lowerlevel", "upperlevel"]).len().filter(pl.col("len") > 1).is_empty()

    # Sr II in the zztar layout has five groups that match on the levels AND both labels. Their
    # loggf differs, by as much as -2.848 against -1.547. Those are separate lines. To keep only the
    # first would discard the stronger of the two, so the strength is part of the key.
    srii = readkuruczdata.parse_gfall(
        str(PYDIR / ".." / "atomic-data-kurucz" / "test_sample" / "zztar" / "gf3801.all.zst")
    ).collect()
    withlabels = [*levelkey, "label_lower", "label_upper"]
    assert srii.height - srii.unique(withlabels).height == 5
    assert srii.height - srii.unique([*withlabels, "loggf"]).height == 0

    # the surviving row keeps one line's A, not the sum of the two
    levelid_of_name = dict(dflevels.select("levelname", "levelid").iter_rows())
    lower = levelid_of_name["s5p z3P,enpercm=23776.241,j=1.0"]
    upper = levelid_of_name["d5d g3D,enpercm=65132.0,j=1.0"]
    kept = transitions.filter((pl.col("lowerlevel") == lower) & (pl.col("upperlevel") == upper))
    assert kept.height == 1
    assert kept["A"].item() == pytest.approx(3.805e8, rel=1e-3)


def test_write_phixs_data_keeps_a_table_with_no_threshold():
    """A cross section is real data; a threshold ARTIS never reads is not a reason to drop it."""
    from artisatomic.output import write_phixs_data

    args = phixs_args(optimaltemperature=3000, nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[1.0, 0.5], [2.0, 1.0]])
    targetfractions = [[(0, 1.0)], [(0, 1.0)]]
    thresholds = np.array([13.6, np.nan])

    out = io.StringIO()
    write_phixs_data(out, 8, 1, crosssections, targetfractions, thresholds, args, io.StringIO())
    written = out.getvalue()

    # one header line per level: both get a table, where the writer used to discard level 2
    headers = [line for line in written.splitlines() if line.split()[0] == "8"]
    assert len(headers) == 2
    assert headers[0].split()[-2:] == ["1", "1.360000E+01"]
    # the writer puts the unknown threshold as zero, not as a NaN that the reader cannot parse
    assert headers[1].split()[-2:] == ["2", "0.000000E+00"]
    assert "nan" not in written.lower()

    # ...and level 2's cross sections are all there
    assert written.splitlines()[4:] == ["  2.00000000E+00", "  1.00000000E+00"]


def test_readfloers25data_extend_ion_list_skips_hidden_files(tmp_path, monkeypatch):
    """A "._" copy of a level file, as a macOS archive extracted on Linux leaves, names no ion."""
    from artisatomic import readfloers25data

    for name in ("70YbII_levels_calib.txt", "._70YbII_levels_calib.txt", "._57LaIII_levels_uncalib.txt"):
        (tmp_path / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(readfloers25data, "get_basepath", lambda withforbidden: tmp_path)  # ruff: ignore[unused-lambda-parameter]
    # Without the test mode, the search of the private folder runs first, and the folder of this
    # test is the public folder and the private folder. The result must not depend on the mode.
    monkeypatch.setattr(readfloers25data, "TESTMODE", True)

    assert readfloers25data.extend_ion_list([]) == [(70, [(2, "floers25calib")])]


def test_readtanakajpltdata_reads_a_transition_with_a_wide_wavelength_field(tmp_path, monkeypatch):
    """A wavelength of 1e9 nm or more is one character wider than its field and moves g_u*A right.

    Fe II 455 -> 454 in data_v2.1 is such a line. A cut at fixed positions read "2.386e-1" from
    "2.386e-13". The reader splits the line on white space instead.
    """
    from artisatomic import readtanakajpltdata

    lines = [
        "# Japan-Lithuania Opacity Database for Kilonova (version 1.1)",
        "# Se I ",
        "# 34 1 ",
        "# 3 2 ",
        "# CLOSED=  1s+  2s+ ",
        "# IP = 9.752 ",
        "# Energy levels ",
        "# num  weight parity      E(eV)      configuration ",
        "      1   5.0  even  0.0000000e+00 {  4s+ 2  4p- 2  4p+ 2 } ",
        "      2   3.0  even  3.1167385e-01 {  4s+ 2  4p- 1  4p+ 3 } ",
        "      3   3.0   odd  3.1167481e-01 {  4s+ 2  4p+ 4 } ",
        "# Transitions ",
        "# num_u   num_l   wavelength(nm)     g_u*A      log(g_l*f)",
        "      3       1      3977.982     5.619e+05        -3.037 ",
        "      3       2 1290010779.045     2.386e-13        -8.225 ",
    ]
    (tmp_path / "34_1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)

    _ionization_energy_ev, dflevels, dftransitions = readtanakajpltdata.read_levels_and_transitions(
        34, 1, io.StringIO()
    )

    assert dflevels.height == 3
    # the file gives g_u * A, and the upper level has g = 3
    assert dftransitions.sort("lowerlevel")["A"].to_list() == pytest.approx([5.619e5 / 3, 2.386e-13 / 3], rel=1e-12)


def test_readtanakajpltdata_records_the_header_with_a_joined_paper_line(tmp_path, monkeypatch):
    """The v2.1 header of Se III continues its paper line on a line with no #, and the ion name line repeats the title."""
    from artisatomic import readtanakajpltdata
    from artisatomic.base import IonLog

    lines = [
        "# Japan-Lithuania Opacity Database for Kilonova (version 2.1)",
        '# L. Kitoviene, G. Gaigalas, "Theoretical Investigation of the Ge',
        'Sequence" Journal of Physical and Chemical Reference Data 53 (2024) 033101.',
        "# Se III ",
        "# 34 3 ",
        "# 1 0 ",
        "#  ",
        "# IP = 31.697 ",
        "# Energy levels ",
        "# num  weight parity      E(eV)      configuration ",
        "      1   1.0  even  0.0000000e+00 {  4s+ 2 } ",
        "# Transitions ",
        "# num_u   num_l   wavelength(nm)     g_u*A      log(g_l*f)",
    ]
    (tmp_path / "34_3.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = IonLog(io.StringIO())

    _ionization_energy_ev, dflevels, _dftransitions = readtanakajpltdata.read_levels_and_transitions(34, 3, flog)

    assert dflevels.height == 1
    recorded = [line for line in flog.comments["adata"] if "come from" not in line]
    assert recorded == [
        "Japan-Lithuania Opacity Database for Kilonova (version 2.1)",
        (
            'L. Kitoviene, G. Gaigalas, "Theoretical Investigation of the Ge'
            ' Sequence" Journal of Physical and Chemical Reference Data 53 (2024) 033101.'
        ),
    ]
    assert recorded == [line for line in flog.comments["transitiondata"] if "come from" not in line]


def test_write_adata_writes_a_negative_zero_energy_as_zero():
    """A ground state read as -0.0 cm^-1 writes without a minus sign."""
    dflevels = leveltuples_to_pldataframe(
        pl.DataFrame(
            {
                "levelname": ["gs"],
                "g": [1.0],
                "energyabovegsinpercm": [-0.0],
                "lambdaangstrom": [911.0],
                "hillierlevelid": [1],
                "parity": [0],
            }
        )
    )
    buf = io.StringIO()
    write_adata(buf, 13, 5, dflevels, 100.0, [0], io.StringIO())
    energyfield = buf.getvalue().splitlines()[1].split()[1]
    assert energyfield == "0.0000000000000000"


def test_write_phixs_data_rejects_a_single_target_fraction_below_one():
    """A single target implies a fraction of 1.0 in the short output form, so 0.995 is an error."""
    from artisatomic.output import write_phixs_data

    args = phixs_args(nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[1.0, 0.5]])
    thresholds = np.array([13.6])
    with pytest.raises(ValueError, match=r"sum to 0\.99500"):
        write_phixs_data(io.StringIO(), 8, 1, crosssections, [[(0, 0.995)]], thresholds, args, io.StringIO())
    # 1.0 within the tolerance passes
    write_phixs_data(io.StringIO(), 8, 1, crosssections, [[(0, 1.0 - 1e-7)]], thresholds, args, io.StringIO())


def test_get_photoiontargetfractions_merges_targets_that_match_one_level():
    """A matched route and a route that falls back to the ground state can come to the same level."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["3s2_3p6_4s_2Se[1/2]"], "g": [2.0]})
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1],
            "levelname": ["3s2_3p6_1Se[0]", "3s2_3p5_4s_3Po[2]"],
            "g": [1.0, 5.0],
        }
    )
    # the first route matches the ground state, and the second matches nothing and falls back to it
    targetconfigs: list[list[tuple[str, float]] | None] = [[("3s2_3p6_1Se", 0.7), ("3s2_3p6_1So", 0.3)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    # one entry only, with the two fractions added, and not the same target two times
    assert targetlist == [[(0, 1.0)]]


def test_get_photoiontargetfractions_shares_a_target_over_its_j_levels():
    """A matched configuration is still split over its J levels by statistical weight."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["2s2_2p4_3Pe[2]"], "g": [5.0]})
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "levelname": ["2s2_2p3_4So[3/2]", "2s2_2p3_2Do[5/2]", "2s2_2p3_2Do[3/2]"],
            "g": [4.0, 6.0, 4.0],
        }
    )
    targetconfigs: list[list[tuple[str, float]] | None] = [[("2s2_2p3_2Do", 1.0)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    assert targetlist == [[(1, 0.6), (2, 0.4)]]


def test_get_photoiontargetfractions_matches_a_parenthesised_target():
    """F II names '2s2_2p3(2Do)' where F III has '2s2_2p3_2Do', so the separators must not decide."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["2s2_2p4_3Pe[2]"], "g": [5.0]})
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "levelname": ["2s2_2p3_4So[3/2]", "2s2_2p3_2Do[5/2]", "2s2_2p3_2Do[3/2]"],
            "g": [4.0, 6.0, 4.0],
        }
    )
    targetconfigs: list[list[tuple[str, float]] | None] = [[("2s2_2p3(2Do)", 1.0)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    # the two J levels of 2Do, by statistical weight, and not the ground state fallback
    assert targetlist == [[(1, 0.6), (2, 0.4)]]


def test_get_photoiontargetfractions_matches_a_target_with_no_separators():
    """O IV names '2s2p3Po' where O V has '2s_2p_3Po'."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["2s2_2p_2Po[1/2]"], "g": [2.0]})
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1],
            "levelname": ["2s2_1Se[0]", "2s_2p_3Po[1]"],
            "g": [1.0, 3.0],
        }
    )
    targetconfigs: list[list[tuple[str, float]] | None] = [[("2s2p3Po", 1.0)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    assert targetlist == [[(1, 1.0)]]


def test_get_photoiontargetfractions_keeps_the_ground_state_for_a_different_term():
    """K I names '3s2_3p6_1So' where K II has '3s2_3p6_1Se'. The parity differs, so it must not match."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["3s2_3p6_4s_2Se[1/2]"], "g": [2.0]})
    # The level with the other parity is not at level id 0 here. Level id 0 is also the result
    # for a name with no match, so a match of that level would not show.
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1],
            "levelname": ["3s2_3p5_4s_3Po[2]", "3s2_3p6_1Se[0]"],
            "g": [5.0, 1.0],
        }
    )
    targetconfigs: list[list[tuple[str, float]] | None] = [[("3s2_3p6_1So", 1.0)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    assert targetlist == [[(0, 1.0)]]


def test_get_photoiontargetfractions_rejects_an_ambiguous_stripped_match():
    """Two upper ion names that differ only in their separators give no target that the resolver can share."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["3d7_a4Fe[9/2]"], "g": [10.0]})
    # the two names are different levels, but they become one string with the separators removed
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1],
            "levelname": ["3d6(5D)4s_a6De[9/2]", "3d6_5D_4s_a6De[9/2]"],
            "g": [10.0, 10.0],
        }
    )
    targetconfigs: list[list[tuple[str, float]] | None] = [[("3d6(5D)4sa6De", 1.0)]]

    with pytest.raises(ValueError, match="matched more than one level name"):
        readhillierdata.get_photoiontargetfractions(
            dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
        )


def test_get_photoiontargetfractions_matches_a_slash_target_with_separators_removed():
    """Each part of a slash target gets its own second comparison, so two matched names are not ambiguous."""
    from artisatomic import readhillierdata

    dfenergy_levels = pl.DataFrame({"levelid": [0], "levelname": ["2s2_2p4_3Pe[2]"], "g": [5.0]})
    dfenergy_levels_upperion = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "levelname": ["2s2_2p3_4So[3/2]", "2s2_2p3_2Do[5/2]", "2s2_2p3_2Po[1/2]"],
            "g": [4.0, 6.0, 2.0],
        }
    )
    # each part matches exactly one name, so the parts share the fraction as the exact comparison does
    targetconfigs: list[list[tuple[str, float]] | None] = [[("2s2_2p3(2Do)/2s2_2p3(2Po)", 1.0)]]

    targetlist = readhillierdata.get_photoiontargetfractions(
        dfenergy_levels, dfenergy_levels_upperion, targetconfigs, IonLog(io.StringIO())
    )

    assert targetlist == [[(1, 0.75), (2, 0.25)]]


def test_strip_name_separators():
    """The underscore and the parentheses go; nothing else changes."""
    from artisatomic.readhillierdata import strip_name_separators

    assert strip_name_separators("2s2_2p3(2Do)") == "2s22p32Do"
    assert strip_name_separators("2s2_2p3_2Do") == "2s22p32Do"
    assert strip_name_separators("3d6(5D)4sa6De") == "3d65D4sa6De"
    assert strip_name_separators("3d6(5D)4s_a6De") == "3d65D4sa6De"
    # a different term stays different
    assert strip_name_separators("3s2_3p6_1So") != strip_name_separators("3s2_3p6_1Se")


def test_write_phixs_data_rejects_a_duplicated_target():
    """A target level that occurs two times would give the same target two fractions in ARTIS."""
    from artisatomic.output import write_phixs_data

    args = phixs_args(optimaltemperature=3000, nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[1.0, 0.5]])
    targetfractions = [[(0, 0.4), (1, 0.3), (0, 0.3)]]
    thresholds = np.array([13.6])

    out = io.StringIO()
    with pytest.raises(ValueError, match="occur more than one time"):
        write_phixs_data(out, 8, 1, crosssections, targetfractions, thresholds, args, io.StringIO())

    # the level fails before any part of the ion goes out
    assert not out.getvalue()


def test_write_phixs_data_rejects_a_bad_fraction_sum_before_output():
    """A bad fraction sum fails before any part of the ion goes out."""
    from artisatomic.output import write_phixs_data

    args = phixs_args(optimaltemperature=3000, nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[1.0, 0.5]])
    targetfractions = [[(0, 0.4), (1, 0.3)]]
    thresholds = np.array([13.6])

    out = io.StringIO()
    with pytest.raises(ValueError, match="sum to"):
        write_phixs_data(out, 8, 1, crosssections, targetfractions, thresholds, args, io.StringIO())

    assert not out.getvalue()


def test_log_degenerate_transitions():
    """ARTIS drops a transition whose two levels have one energy, so artisatomic reports it."""
    from artisatomic.output import log_degenerate_transitions

    dflevels = pl.DataFrame(
        {"levelid": [0, 1, 2], "energyabovegsinpercm": [0.0, 100.0, 100.0]},
        schema={"levelid": pl.Int64, "energyabovegsinpercm": pl.Float64},
    )

    def warnings_for(dftransitions: pl.DataFrame) -> str:
        flog = io.StringIO()
        log_degenerate_transitions(flog, dflevels, dftransitions)
        return flog.getvalue()

    # levels 1 and 2 share an energy, so the log reports that pair and not the other
    degenerate = pl.DataFrame({"lowerlevel": [1], "upperlevel": [2], "A": [0.0], "coll_str": [-2.0]})
    assert "1 transitions connect two levels of the same energy" in warnings_for(degenerate)
    assert "(0 of them with a collision strength)" in warnings_for(degenerate)

    ok = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [1.0], "coll_str": [-1.0]})
    assert not warnings_for(ok)

    # a tabulated upsilon on such a pair is real data that ARTIS will not use, so the log counts it
    withupsilon = degenerate.with_columns(coll_str=pl.lit(0.5))
    assert "(1 of them with a collision strength)" in warnings_for(withupsilon)

    # a transitions frame with no coll_str column still reports the pair, and counts none
    nocollstr = pl.DataFrame({"lowerlevel": [1], "upperlevel": [2], "A": [0.0]})
    assert "(0 of them with a collision strength)" in warnings_for(nocollstr)

    # the log reports a pair whose lower id has the higher energy on its own line, not as degenerate
    inverted = pl.DataFrame({"lowerlevel": [1], "upperlevel": [0], "A": [1.0]})
    assert "1 transitions have a lower level id whose energy is above" in warnings_for(inverted)
    assert "same energy" not in warnings_for(inverted)

    # the function cannot check a level frame with no energy column, and must stay silent, not raise
    flog = io.StringIO()
    log_degenerate_transitions(flog, dflevels.drop("energyabovegsinpercm"), degenerate)
    assert not flog.getvalue()


def test_read_photoionizations_without_data_gives_empty_arrays():
    """An ion with no QUB cross sections must give the empty arrays, not zero-filled ones.

    iondata.read_ion_data() reads a zero-filled array as data and then skips the hydrogenic
    estimate. The output would then hold the ion with no cross sections at all.
    """
    args = phixs_args()
    dfenergylevels = pl.DataFrame({"levelname": ["a"] * 5})
    phixs = readadasdata.read_photoionizations(38, 1, dfenergylevels, args, io.StringIO())
    crosssections, targetfractions, thresholds = phixs.crosssections, phixs.targetfractions, phixs.thresholds_ev
    assert targetfractions is not None
    assert crosssections.shape == (0, 100)
    assert targetfractions == []
    assert thresholds.shape == (0,)

    # The QUB Co II tables are for CMFGEN levels. Co II through the "adas" handler has ADAS levels.
    flog = io.StringIO()
    assert readadasdata.read_photoionizations(27, 2, dfenergylevels, args, flog).crosssections.size == 0
    assert "The ADAS data has no photoionisation cross sections for this ion." in flog.getvalue()


def test_fill_missing_phixs_thresholds():
    """fill_missing_phixs_thresholds() derives a missing threshold as ARTIS does."""
    from artisatomic.iondata import IonData
    from artisatomic.output import fill_missing_phixs_thresholds

    def makeion(ion_stage, ionpot, energiespercm, targets, thresholds):
        return IonData(
            ion_stage=ion_stage,
            handler="test",
            is_top_ion=False,
            ionization_energy_ev=ionpot,
            dfenergylevels=pl.DataFrame({"energyabovegsinpercm": energiespercm}),
            dftransitions=pl.DataFrame(),
            dfupsilon=upsilon_frame({}),
            photoion_targetconfigs=None,
            photoionization_crosssections=np.zeros((len(energiespercm), 1)),
            photoionization_targetfractions=targets,
            photoionization_thresholds_ev=np.array(thresholds),
        )

    percm_per_ev = 1.0 / hc_in_ev_cm
    # this ion: ground state and a level 2 eV up. Upper ion: ground state and a level 1 eV up.
    ion = makeion(1, 10.0, [0.0, 2.0 * percm_per_ev], [[(0, 1.0)], [(1, 1.0)]], [np.nan, np.nan])
    upperion = makeion(2, 25.0, [0.0, 1.0 * percm_per_ev], [], [])

    filled = fill_missing_phixs_thresholds(ion, upperion, io.StringIO())

    # ionisation energy + target level energy - this level's energy
    assert filled[0] == pytest.approx(10.0 + 0.0 - 0.0)
    assert filled[1] == pytest.approx(10.0 + 1.0 - 2.0)

    # a threshold that the reader did give stays as it is, and so does one with no upper ion to look in
    given = makeion(1, 10.0, [0.0], [[(0, 1.0)]], [7.5])
    assert fill_missing_phixs_thresholds(given, upperion, io.StringIO())[0] == pytest.approx(7.5)
    assert np.isnan(fill_missing_phixs_thresholds(ion, None, io.StringIO())[0])

    # a level at or above the continuum has no edge to describe, so it keeps its NaN
    above = makeion(1, 1.0, [5.0 * percm_per_ev], [[(0, 1.0)]], [np.nan])
    assert np.isnan(fill_missing_phixs_thresholds(above, upperion, io.StringIO())[0])


def test_resolve_coll_str_negative_upsilon_is_a_forbidden_marker():
    """A reader's negative upsilon says "forbidden, no value", and resolve_coll_str() must not read it as permitted.

    readhillierdata writes -2 for the J pairs within a term. Those pairs carry no A. A permitted
    flag would therefore send them to the van Regemorter formula (van Regemorter 1962, ApJ, 136,
    906-915, doi:10.1086/147445) with an oscillator strength of zero, which is no collisional
    coupling at all. The -2 asks instead for the approximation of Axelrod (1980, PhD thesis,
    University of California, Santa Cruz).
    """
    from artisatomic.output import resolve_coll_str

    # neither level has a parity or a J, so nothing but the upsilon can decide
    dflevels = pl.DataFrame(
        {"levelid": [0, 1], "parity": [None, None], "j": [None, None]},
        schema={"levelid": pl.Int64, "parity": pl.Int64, "j": pl.Float64},
    )
    dftransitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [0.0]})
    joined = add_level_ids_forbidden(dflevels, dftransitions)

    # add_level_ids_forbidden() cannot tell on its own
    assert joined["forbidden"].to_list() == [False]

    # a negative upsilon makes the flag true, and coll_str repeats it
    resolved = resolve_coll_str(joined.with_columns(upsilon=pl.lit(-2.0)))
    assert resolved["forbidden"].to_list() == [True]
    assert resolved["coll_str"].to_list() == [-2.0]
    assert "upsilon" not in resolved.columns

    # a real upsilon passes through and leaves the flag alone
    real = resolve_coll_str(joined.with_columns(upsilon=pl.lit(0.5)))
    assert real["forbidden"].to_list() == [False]
    assert real["coll_str"].to_list() == [0.5]

    # only a missing upsilon reaches -1, and a zero is a real collision strength
    assert resolve_coll_str(joined.with_columns(upsilon=pl.lit(None, dtype=pl.Float64)))["coll_str"].to_list() == [-1.0]
    assert resolve_coll_str(joined.with_columns(upsilon=pl.lit(0.0)))["coll_str"].to_list() == [0.0]

    # ...and a missing upsilon on a pair the parities already forbid gives -2
    sameparity = pl.DataFrame(
        {"levelid": [0, 1], "parity": [1, 1], "j": [None, None]},
        schema={"levelid": pl.Int64, "parity": pl.Int64, "j": pl.Float64},
    )
    forbidden = add_level_ids_forbidden(sameparity, dftransitions).with_columns(upsilon=pl.lit(None, dtype=pl.Float64))
    assert resolve_coll_str(forbidden)["coll_str"].to_list() == [-2.0]


def test_fill_missing_phixs_thresholds_treats_a_negative_as_missing():
    """A reader marks a threshold it does not have in two ways, and both have to count.

    The arrays start as NaN. threshold_is_known() also counts a value at or below zero as missing.
    readadasdata wrote -1.0 at one time, and only NaN counted then. That left every ADAS level with
    its -1 and made the calculation dead code for the one reader that asks for it.
    """
    from artisatomic.iondata import IonData
    from artisatomic.output import fill_missing_phixs_thresholds

    def makeion(ion_stage, ionpot, energiespercm, targets, thresholds):
        return IonData(
            ion_stage=ion_stage,
            handler="test",
            is_top_ion=False,
            ionization_energy_ev=ionpot,
            dfenergylevels=pl.DataFrame({"energyabovegsinpercm": energiespercm}),
            dftransitions=pl.DataFrame(),
            dfupsilon=upsilon_frame({}),
            photoion_targetconfigs=None,
            photoionization_crosssections=np.zeros((len(energiespercm), 1)),
            photoionization_targetfractions=targets,
            photoionization_thresholds_ev=np.array(thresholds),
        )

    upperion = makeion(2, 25.0, [0.0], [], [])
    # the two marks for "no value": NaN and readadasdata's -1
    ion = makeion(1, 17.084, [0.0, 0.0], [[(0, 1.0)], [(0, 1.0)]], [np.nan, -1.0])

    filled = fill_missing_phixs_thresholds(ion, upperion, io.StringIO())

    # a ground state that ionises to the upper ion's ground state has the ionisation energy itself
    assert filled[0] == pytest.approx(17.084)
    assert filled[1] == pytest.approx(17.084)


def test_get_nist_ionization_energies_ev():
    """The NIST loader gives a float for each listed energy, and no entry for a blank one.

    The NIST table ends with footnotes and leaves the energy blank when NIST lists none. Both
    must stay out of the result, so a caller gets a KeyError and not a NaN.
    """
    from artisatomic.base import get_nist_ionization_energies_ev

    energies = get_nist_ionization_energies_ev()

    assert energies[1, 1] == pytest.approx(13.598434599702)
    assert energies[26, 2] == pytest.approx(16.19921)
    assert all(isinstance(z, int) and isinstance(stage, int) for z, stage in energies)
    assert all(isinstance(value, float) and np.isfinite(value) for value in energies.values())
    # Rf XV has a blank energy
    assert (104, 15) not in energies


def test_parse_nist_ionization_table():
    """The parser keeps the provenance lines, stops at the footnotes, and rejects a row that does not parse."""
    from artisatomic.base import parse_nist_ionization_table

    header = "At. num\tSp. Name\tIon Charge\tPrefix\tIonization Energy (a) (eV)\tSuffix\n"
    rows = '"26"\t"Fe I"\t"0"\t""\t"7.9"\t""\n"26"\t"Fe II"\t"+1"\t""\t"16.2"\t""\n"26"\t"Fe III"\t"+2"\t""\t""\t""\n'
    # the footnote holds a tab, which would break the column count if the parser reached it
    footer = "Notes:\n(a) Uncertainty\tof the listed value is unknown.\n"

    provenance, energies = parse_nist_ionization_table("# Source: NIST ASD\n# Date: 2022\n" + header + rows + footer)
    assert provenance == ["Source: NIST ASD", "Date: 2022"]
    assert energies == {(26, 1): 7.9, (26, 2): 16.2}

    with pytest.raises(ValueError, match="does not parse"):
        parse_nist_ionization_table(header + rows + '"26"\t"Fe IV"\t"+3"\t""\t"abc"\t""\n')
    with pytest.raises(ValueError, match="non-finite"):
        parse_nist_ionization_table(header + rows + '"26"\t"Fe IV"\t"+3"\t""\t"nan"\t""\n')


def test_readmonsdata_reads_the_sample(monkeypatch):
    """Read Ce V from the committed sample and check the first level and transition."""
    monkeypatch.setattr(readmonsdata, "datafilepath", PYDIR / ".." / "atomic-data-mons" / "test_sample")
    ionization_energy_ev, dflevels, dftransitions = readmonsdata.read_levels_and_transitions(58, 5, io.StringIO())

    assert ionization_energy_ev == 65.55  # the NIST table gives Ce V exactly this value
    assert dflevels.height == 450
    assert dftransitions.height == 17139
    # the level file has no energy order, so the reader finds the ground state by its energy
    assert dflevels["energyabovegsinpercm"][0] == 0.0
    assert dflevels["g"][0] == 1.0
    assert dflevels["j"][0] == 0.0
    assert dflevels["energyabovegsinpercm"][1] == pytest.approx(123734.52825648028)
    assert dflevels["g"][1] == 3.0
    assert dflevels["j"][1] == 1.0
    assert dflevels["parity"].is_null().all()

    # first line of the transition file: 269.5076 Angstrom from the ground state with gf=2.588659e-03.
    # The upper level is therefore the highest level of the sample (371047.04 cm^-1, g=3).
    # A = gf / (1.49919e-16 g_upper lambda^2), where the third column of the file gives gf and not f.
    first = dftransitions.row(0, named=True)
    assert first["lowerlevel"] == 0
    assert first["upperlevel"] == 449
    assert first["A"] == pytest.approx(7.9241887e07, rel=1e-6)

    # 32 lines of the sample transition file have the ground state as their lower level, and none
    # has it as the upper level
    counts = transition_count_of_level(dftransitions, dflevels.height)
    assert counts[0] == 32
    assert sum(counts) == 2 * dftransitions.height


def test_get_nearest_level_indices():
    """Check the binary search for the two closest levels, including the ends of the range and a tie."""
    sorted_energies = np.array([0.0, 10.0, 20.0, 30.0])
    energies = np.array([-5.0, 0.4, 4.9, 5.0, 5.1, 19.9, 35.0])
    nearest, secondnearest = readmonsdata.get_nearest_level_indices(sorted_energies, energies)
    assert nearest.tolist() == [0, 0, 0, 0, 1, 2, 3]
    assert secondnearest.tolist() == [1, 1, 1, 1, 0, 1, 2]

    # the second closest level is on the same side as the closest level, and not across the energy
    nearest, secondnearest = readmonsdata.get_nearest_level_indices(
        np.array([100.0, 100.01, 105.0]), np.array([100.02, 99.0, 106.0])
    )
    assert nearest.tolist() == [1, 0, 2]
    assert secondnearest.tolist() == [0, 1, 1]

    # a table of one level cannot give an index of minus one
    onelevel, onelevel_second = readmonsdata.get_nearest_level_indices(np.array([5.0]), np.array([1.0, 9.0]))
    assert onelevel.tolist() == [0, 0]
    assert onelevel_second.tolist() == [0, 0]


def test_readmonsdata_matches_the_tagged_energy_of_a_single_level():
    """An ion with one level has no pair of neighbours to compare, so each energy gets that level."""
    levels, untagged, second = readmonsdata.match_tagged_levels(
        np.array([1.0]), np.array([1000.0]), np.array([1.0, 2.0])
    )
    assert levels.tolist() == [0, 0]
    assert untagged.tolist() == [1]
    assert second.tolist() == [0]


def test_mons_tagged_energy_names_the_level():
    """The tag of the transition file picks the level where the closest energy picks its neighbour.

    The levels 1 and 2 are 2e-6 apart (1000 cm^-1). Level 1 has J = 6, so its tag of 6.01e-6 puts its
    transition energy nearer to level 2 than to level 1.
    """
    energies = np.array([0.0, 100.0, 100.000002])
    j_arr = np.array([0.0, 6.0, 1.0])
    tagged = readmonsdata.tagged_level_energies(energies, j_arr)
    assert tagged.tolist() == pytest.approx([1e-8, 100.0 + 6e-6 + 1e-8, 100.000002 + 1e-6 + 1e-8], abs=1e-12)
    # two levels of one J: the second has n = 2
    assert readmonsdata.tagged_level_energies(np.array([5.0, 6.0]), np.array([2.0, 2.0])).tolist() == pytest.approx(
        [5.0 + 2e-6 + 1e-8, 6.0 + 2e-6 + 2e-8], abs=1e-12
    )

    transitionenergies = np.array([tagged[1], tagged[2], 50.0])
    levels, untagged, _ = readmonsdata.match_tagged_levels(tagged, energies * 1000, transitionenergies)
    assert levels.tolist() == [1, 2, 0]
    assert untagged.tolist() == [2]
    closest, _ = readmonsdata.get_nearest_level_indices(energies * 1000, transitionenergies[:1] * 1000)
    assert closest.tolist() == [2]


def test_mons_warning_counts_a_second_level_inside_the_match_tolerance(tmp_path, monkeypatch):
    """The warning counts a second level inside the match tolerance, also if it is further away than the first level.

    The lower energy of the transition is 0.01 cm^-1. The levels at 0 and at 0.04 cm^-1 are 0.01 and 0.03 cm^-1
    away. The upper energy is 100.01 cm^-1, and only the level at 100 cm^-1 is inside the tolerance.
    """
    with zipfile.ZipFile(tmp_path / readmonsdata.levels_archive, "w") as archive:
        archive.writestr(readmonsdata.levels_member(58, 5), "0.0,0\n0.00004,1\n0.1,0\n")
    with zipfile.ZipFile(tmp_path / readmonsdata.transitions_archive, "w") as archive:
        archive.writestr(readmonsdata.transitions_member(58, 5), "1000000,0.00001,1\n")
    monkeypatch.setattr(readmonsdata, "datafilepath", tmp_path)
    flog = io.StringIO()

    _, _, transitions = readmonsdata.read_levels_and_transitions(58, 5, flog)

    assert transitions.select("lowerlevel", "upperlevel").row(0) == (0, 2)
    assert (
        "WARNING: For 1 level matches with no tagged energy, a second level is also within 0.05 cm^-1 of the energy"
        " in the transition file." in flog.getvalue()
    )


def test_readfloers25data_pertype_merge_swap_and_forbidden(monkeypatch, tmp_path):
    """The per-type Floers+25 files merge duplicate level pairs and set the forbidden flag.

    A reversed row (Lower > Upper) swaps into energy order first, so both orientations of a
    pair merge into one row with the summed A. A merged row is forbidden only when no E1 line
    contributes to it. The committed test_sample data has none of these cases, so this test
    builds the files itself.
    """
    header = "Test table\n--\n--\n--\n"
    (tmp_path / "57LaII_levels_calib.txt").write_text(
        header + " Index Energy J Parity Configuration\n 0 0.0 0 0 5d1\n 1 100.0 1 1 5p1\n 2 200.0 2 0 4f1\n"
    )
    transheader = header + " Lower Upper A Type E_Transition WV_Transition\n"
    (tmp_path / "57LaII_transitions_calib_E1.txt").write_text(transheader + " 0 1 1.0e+06 E1 1000.00 100000.00\n")
    # the row to level 9 references a level that the levels file does not list: discard it
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(
        transheader
        + " 0 1 2.0e+00 M1 1000.00 100000.00\n 0 2 2.0e+00 M1 1000.00 100000.00\n 0 9 4.0e+00 M1 1000.00 100000.00\n"
    )
    # the E2 row is in reverse order on purpose: it must swap and then merge with the M1 row
    (tmp_path / "57LaII_transitions_calib_E2.txt").write_text(transheader + " 2 0 3.0e+00 E2 1000.00 100000.00\n")

    from artisatomic import readfloers25data

    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    flog = io.StringIO()
    _, dflevels, dftransitions = readfloers25data.read_levels_and_transitions(
        57, 2, flog, calibrated=True, withforbidden=True
    )
    assert "The reader discarded 1 transitions" in flog.getvalue()

    assert dflevels.height == 3
    rows = {
        (lower, upper): (A, forbidden)
        for upper, lower, A, forbidden in dftransitions[["upperlevel", "lowerlevel", "A", "forbidden"]].iter_rows()
    }
    # the pair 0-1 has an E1 line and an M1 line, so it is permitted
    assert rows == {(0, 1): (1.0e6 + 2.0, False), (0, 2): (5.0, True)}
    assert dflevels["levelname"].to_list() == ["5d1 J=0 index=0", "5p1 J=1 index=1", "4f1 J=2 index=2"]
    assert transition_count_of_level(dftransitions, dflevels.height) == [2, 1, 1]

    # an unknown transition type must stop the run rather than count as forbidden
    (tmp_path / "57LaII_transitions_calib_E2.txt").write_text(transheader + " 2 0 3.0e+00 XX 1000.00 100000.00\n")
    with pytest.raises(ValueError, match="Unknown transition type"):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)


def test_readfloers25data_discards_a_row_whose_wavelength_disagrees_with_its_energy(monkeypatch, tmp_path):
    """A row whose wavelength and transition energy disagree must not put its A value on a level pair.

    The M1 file and the E2 file of the private Ce III set have such rows. The wavelength and the A
    value of the row belong to a different level pair than the two indices of the row. The tolerance
    must permit the rounding of the two values to two decimal places.
    """
    from artisatomic import readfloers25data

    header = "Test table\n--\n--\n--\n"
    (tmp_path / "57LaII_levels_calib.txt").write_text(
        header + " Index Energy J Parity Configuration\n 0 0.0 0 0 5d1\n 1 100.0 1 0 5p1\n 2 200.0 2 0 4f1\n"
    )
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(
        header
        + " Lower Upper A Type E_Transition WV_Transition\n"
        # 1e8 / 3695.24 = 27061.84, which the rounding of the wavelength explains
        + " 0 1 2.0e+00 M1 27061.82 3695.24\n"
        # 1e8 / 5000.00 = 20000.00, so this wavelength belongs to a different line
        + " 0 2 4.0e+00 M1 27061.82 5000.00\n"
        # a row in reverse order can have a negative transition energy
        + " 2 1 8.0e+00 M1 -100.00 1000000.00\n"
    )

    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    flog = io.StringIO()
    _, _, dftransitions = readfloers25data.read_levels_and_transitions(57, 2, flog, calibrated=True, withforbidden=True)

    assert "The reader discarded 1 transitions whose wavelength disagrees with their transition energy" in (
        flog.getvalue()
    )
    assert sorted(dftransitions.select("lowerlevel", "upperlevel", "A").iter_rows()) == [(0, 1, 2.0), (1, 2, 8.0)]

    # a file with no wavelength column cannot have the check, so the reader stops
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(
        header + " Lower Upper A Type E_Transition\n 0 1 2.0e+00 M1 27061.82\n"
    )
    with pytest.raises(ValueError, match=r"has no \['WV_Transition'\]"):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)


def test_readfloers25data_ragged_rows(monkeypatch, tmp_path):
    """A short row keeps the columns in front of its empty cell. A long row stops the run.

    The Floers+25 tables right-align each value in a cell of a minimum width. A value that is
    wider than its cell moves the rest of the line. A column is not at a fixed character position,
    and the reader splits each line on whitespace. The level tables leave the LS2 cell of a high-l
    level empty, which gives a row of nine tokens against a header of ten. The reader takes no
    column after LS2, so it reads such a row. A row with an extra token moves every value into the
    column on its left, so the reader rejects it.
    """
    from artisatomic import readfloers25data

    header = "Test table\n--\n--\n--\n"
    levelheader = " Index       Z  Charge      Energy       J  Parity  Configuration     LS    LS2    Method\n"
    # the second level has an empty LS2 cell, as a high-l level of the published tables does
    levels = (
        "     0      57       2        0.00     3/2       0            5d1     2D     2D   uncalib\n"
        "     1      57       2   113810.70     9/2       0            5g1     2G          uncalib\n"
    )
    (tmp_path / "57LaII_levels_calib.txt").write_text(header + levelheader + levels)
    transheader = header + " Lower Upper A Type E_Transition WV_Transition\n"
    (tmp_path / "57LaII_transitions_calib_E1.txt").write_text(transheader + " 0 1 1.0e+06 E1 1000.00 100000.00\n")

    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    _, dflevels, _ = readfloers25data.read_levels_and_transitions(
        57, 2, io.StringIO(), calibrated=True, withforbidden=True
    )

    # the short row keeps its Energy, J, Parity and Configuration, which all precede LS2
    assert dflevels["levelname"].to_list() == ["5d1 J=3/2 index=0", "5g1 J=9/2 index=1"]
    assert dflevels["energyabovegsinpercm"].to_list() == [0.0, 113810.70]
    assert dflevels["g"].to_list() == [4, 10]

    # a row with an extra token would move every value into the column on its left
    (tmp_path / "57LaII_levels_calib.txt").write_text(
        header
        + levelheader
        + levels
        + "     2      57       2   200000.00     1/2       1  5f1  2F  2F  uncalib  EXTRA\n"
    )
    with pytest.raises(ValueError, match="have more than 10 tokens"):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)


def test_readfloers25data_degenerate_tables(monkeypatch, tmp_path):
    """A table of no data row gives no transition. A broken table names its own file.

    A per-type file holds the transitions of one type, so an ion with no line of that type has a
    header and no data row. Such a file must add nothing rather than stop the run. A blank line
    between the third rule and the column names is also permitted.
    """
    from xopen import xopen

    from artisatomic import readfloers25data

    header = "Test table\n--\n--\n--\n"
    (tmp_path / "57LaII_levels_calib.txt").write_text(
        header + " Index Energy J Parity Configuration\n 0 0.0 0 0 5d1\n 1 100.0 1 1 5p1\n"
    )
    transheader = " Lower Upper A Type E_Transition WV_Transition\n"
    (tmp_path / "57LaII_transitions_calib_E1.txt").write_text(
        header + transheader + " 0 1 1.0e+06 E1 1000.00 100000.00\n"
    )
    # the M1 file holds no data row, because the ion has no M1 line
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(header + transheader)
    # the E2 file has a blank line between the third rule and the column names
    (tmp_path / "57LaII_transitions_calib_E2.txt").write_text(header + "\n" + transheader)
    # the M2 file is an xz file with no data row. xopen decompresses the xz form into memory for the scan
    with xopen(tmp_path / "57LaII_transitions_calib_M2.txt.xz", "wt", encoding="utf-8") as fout:
        fout.write(header + transheader)

    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    _, dflevels, dftransitions = readfloers25data.read_levels_and_transitions(
        57, 2, io.StringIO(), calibrated=True, withforbidden=True
    )
    assert dftransitions.height == 1
    assert not dftransitions["forbidden"][0]
    assert dflevels["levelname"].to_list()[:2] == ["5d1 J=0 index=0", "5p1 J=1 index=1"]
    assert transition_count_of_level(dftransitions, dflevels.height) == [1, 1] + [0] * (dflevels.height - 2)

    # a file that names none of the columns that the reader takes must say so
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(
        header + " Lower Upper A E_Transition WV_Transition\n 0 1 1.0e+00 1000.00 100000.00\n"
    )
    with pytest.raises(ValueError, match=r"has no \['Type'\]"):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)

    # a file with no column header at all is not a data table
    (tmp_path / "57LaII_transitions_calib_M1.txt").write_text(header)
    with pytest.raises(ValueError, match="Did not find the expected data table"):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)


def test_iondata_handlers_registry():
    """Each handler must keep its own level-name parser and its own return shape.

    The parsers used to be a second table in phixs.py, and the length of the reader's result
    used to give the return shape. Both are registry fields now, so nothing else checks them. A
    parser registered against the wrong handler would give an ion the hydrogenic cross sections
    of another data source. A wrong returns_upsilons would make the unpack fail on the first
    run.
    """
    from artisatomic import groundstatesonlynist
    from artisatomic import readboyledata
    from artisatomic import readdreamdata
    from artisatomic import readlisbondata
    from artisatomic.iondata import handlers

    expected_parsers = {
        "cmfgen": readhillierdata.get_level_valence_n,
        "cmfgen_qubphixs": readhillierdata.get_level_valence_n,
        "kurucz": readkuruczdata.get_level_valence_n,
        "fac": readfacdata.get_level_valence_n,
        "floers25calibwithforbidden": readfloers25data.get_level_valence_n,
        "floers25calib": readfloers25data.get_level_valence_n,
        "floers25uncalib": readfloers25data.get_level_valence_n,
        "tanakajplt": readtanakajpltdata.get_level_valence_n,
        "adas": readadasdata.get_level_valence_n,
    }
    assert {
        name: handler.get_level_valence_n for name, handler in handlers.items() if handler.get_level_valence_n
    } == expected_parsers

    # these handlers have no parser in the registry, so their ions get no hydrogenic estimate
    # and match_hydrogenic_phixs() writes a warning. A registered parser is what changes that.
    assert {name for name, handler in handlers.items() if handler.get_level_valence_n is None} == {
        "boyle",
        "dream",
        "lisbon",
        "mons",
        "gsnist",
    }

    # only the ADAS reader returns collision strengths beside the levels and the transitions. Only
    # it takes args, for the temperature that selects the tabulated collision strengths
    assert {name for name, handler in handlers.items() if handler.returns_upsilons} == {"adas"}
    assert {name for name, handler in handlers.items() if handler.reader_takes_args} == {"adas"}

    # CMFGEN is the one data source with collision strengths in its own file. CMFGEN and the QUB
    # Co data are the two with cross sections.
    assert {name: handler.read_coldata for name, handler in handlers.items() if handler.read_coldata} == {
        "cmfgen": readhillierdata.read_coldata,
        "cmfgen_qubphixs": readhillierdata.read_coldata,
    }
    assert {name: handler.read_phixs for name, handler in handlers.items() if handler.read_phixs} == {
        "cmfgen": readhillierdata.read_phixs_tables,
        "cmfgen_qubphixs": readadasdata.read_cmfgen_qubphixs_photoionizations,
        "adas": readadasdata.read_photoionizations,
    }

    # the readers that the registry calls with (atomic_number, ion_stage, flog[, args])
    expected_readers = {
        "cmfgen": readhillierdata.read_levels_and_transitions,
        "cmfgen_qubphixs": readhillierdata.read_levels_and_transitions,
        "kurucz": readkuruczdata.read_levels_and_transitions,
        "dream": readdreamdata.read_levels_and_transitions,
        "lisbon": readlisbondata.read_levels_and_transitions,
        "fac": readfacdata.read_levels_and_transitions,
        "mons": readmonsdata.read_levels_and_transitions,
        "tanakajplt": readtanakajpltdata.read_levels_and_transitions,
        "gsnist": groundstatesonlynist.read_ground_levels,
        "adas": readadasdata.read_adas_levels_and_transitions,
        "boyle": readboyledata.read_levels_and_transitions,
    }
    for name, reader in expected_readers.items():
        assert handlers[name].read_levels_and_transitions is reader, name

    # the three floers25 entries call one reader and select the data set by keyword, so each
    # entry must bind its own keywords
    expected_keywords = {
        "floers25calibwithforbidden": {"calibrated": True, "withforbidden": True},
        "floers25calib": {"calibrated": True},
        "floers25uncalib": {"calibrated": False},
    }
    for name, keywords in expected_keywords.items():
        reader = handlers[name].read_levels_and_transitions
        assert isinstance(reader, functools.partial)
        assert reader.func is readfloers25data.read_levels_and_transitions
        assert reader.keywords == keywords


def test_console_script_entry_points_resolve():
    """Each console script must name a module and a function that exist.

    The lint job starts all four console scripts with --help. This test checks their declared entry points also.
    """
    from importlib.metadata import entry_points

    declared = {ep.name: ep for ep in entry_points(group="console_scripts") if ep.module.startswith("artisatomic")}
    assert set(declared) == {
        "makeartisatomicfiles",
        "makeartischargetransferfile",
        "makeartisgammaspecfiles",
        "makeartisrecombratefile",
    }

    # the module that defines main(), not the package root: the root re-exports nothing
    assert declared["makeartisatomicfiles"].value == "artisatomic.cli:main"

    for name, entrypoint in declared.items():
        assert callable(entrypoint.load()), name


def test_lchars_orbital_letters_skip_j_p_and_s():
    """The orbital letter sequence gives every letter its own l, so q, r and the letters after t parse correctly.

    The sequence skips J. It also skips P and S at l = 12 and l = 14, because those letters are
    already l = 1 and l = 0. A table that repeated them read a 13q orbital as l = 13. That
    inverted its parity and made the l >= n merge test fire on a real orbital.
    """
    orbitals, twosplusone, term_l, parity, _ = interpret_configuration("13q_2Q")
    assert (orbitals, twosplusone, term_l, parity) == (["13q"], 2, 12, 0)
    assert get_config_parity("13q_2Q") == 0
    assert not has_merged_orbital("13q_2Q")
    assert get_config_parity("14r_2R") == 1
    # w and z are CMFGEN's merge markers at any n. 18w is the whole n = 18 shell (g = 2 x 18^2).
    # l = 17 < 18 must therefore not make it a single orbital with a parity
    assert has_merged_orbital("4z_2Z")
    assert has_merged_orbital("2s2_13w_2W")
    assert has_merged_orbital("2s2_2p3(4So)18w_5W")
    assert has_merged_orbital("3s2_30w_2W")
    assert readhillierdata.get_level_parity("3s2_30w_2W") == -1


def test_interpret_configuration_empty_name():
    """A name with nothing before its J bracket has no parity, and does not raise."""
    assert interpret_configuration("") == ([], -1, -1, -1, -1)
    assert interpret_configuration("[1/2]") == ([], -1, -1, -1, -1)
    assert get_config_parity("") is None
    assert not has_merged_orbital("[3/2]")


def test_parse_ion_handlers_rejects_unknown_handlers_and_bad_entries():
    """A misspelt handler or a malformed entry fails at parse time, before any output file exists."""
    from artisatomic.ionhandlers import parse_ion_handlers

    # the renamed handler is still accepted under its old name
    assert parse_ion_handlers([[26, [[2, "cmfgen"], [3, "qub_data"]]]]) == [(26, [(2, "cmfgen"), (3, "adas")])]

    with pytest.raises(ValueError, match="unknown handler 'cmfgne'"):
        parse_ion_handlers([[26, [[2, "cmfgne"]]]])
    with pytest.raises(TypeError, match="names no handler"):
        parse_ion_handlers([[26, [2]]])
    with pytest.raises(TypeError, match=r"not an \[ion_stage, handler\] pair"):
        parse_ion_handlers([[26, [["2"]]]])
    with pytest.raises(TypeError, match=r"not an \[ion_stage, handler\] pair"):
        parse_ion_handlers([[26, ["2"]]])
    # a file of another shape must name the file, and not give a bare unpack error
    for loaded in (None, {"26": [[2, "cmfgen"]]}):
        with pytest.raises(TypeError, match="does not hold a list"):
            parse_ion_handlers(loaded)
    with pytest.raises(TypeError, match=r"has no list of \[ion_stage, handler\] pairs"):
        parse_ion_handlers([[26, 5]])


def test_add_level_ids_forbidden_name_joins():
    """Name-keyed transitions get their ids in the reader's row order, and a bad name fails.

    An inner join drops a transition whose name matches no level without a word, and a name that
    two levels share multiplies its rows. Both used to print a warning; adata.txt then disagreed
    with transitiondata.txt.
    """
    dflevels = pl.DataFrame({"levelid": [0, 1, 2], "levelname": ["a", "b", "c"], "parity": [0, 1, 0]})
    dftransitions = pl.DataFrame({"namefrom": ["b", "a"], "nameto": ["c", "c"], "A": [1.0, 2.0]})

    result = add_level_ids_forbidden(dflevels, dftransitions)
    assert result["lowerlevel"].to_list() == [1, 0]
    assert result["upperlevel"].to_list() == [2, 2]
    assert result["forbidden"].to_list() == [False, True]

    with pytest.raises(ValueError, match=r"1 transitions have a nameto that matches no level\. The first is 'x'"):
        add_level_ids_forbidden(dflevels, pl.DataFrame({"namefrom": ["a"], "nameto": ["x"], "A": [1.0]}))

    dflevels_duplicate = pl.DataFrame({"levelid": [0, 1, 2], "levelname": ["a", "b", "a"], "parity": [0, 1, 0]})
    with pytest.raises(ValueError, match="More than one level has the name 'a', which is the namefrom of a transition"):
        add_level_ids_forbidden(dflevels_duplicate, pl.DataFrame({"namefrom": ["a"], "nameto": ["b"], "A": [1.0]}))


def test_transition_count_of_level():
    """Both levels of every transition count, by level id, and an id outside the level list fails."""
    dftransitions = pl.DataFrame({"lowerlevel": [0, 0, 1], "upperlevel": [1, 2, 2], "A": [1.0, 1.0, 1.0]})
    assert transition_count_of_level(dftransitions, 4) == [2, 2, 2, 0]
    assert transition_count_of_level(pl.DataFrame(), 3) == [0, 0, 0]
    with pytest.raises(ValueError, match="name level ids 0 to 2, but the ion has 2 levels"):
        transition_count_of_level(dftransitions, 2)


def test_write_transition_data_format():
    """The %-format writer gives the bytes of the f-string it replaced, for every column type."""
    dftransitions = pl.DataFrame(
        {
            "lowerlevel": [0, 1],
            "upperlevel": [1, 2],
            "A": [1.5e-3, 2.0e8],
            "coll_str": [-1.0, 3.5],
            "forbidden": [False, True],
        }
    )
    out = io.StringIO()
    write_transition_data(out, 26, 2, dftransitions, io.StringIO())

    expected = f"{26:7d}{2:7d}{2:12d}\n"
    expected += f"{1:4d} {2:4d} {1.5e-3:11.5e} {-1.0:9.2e} {0:d}\n"
    expected += f"{2:4d} {3:4d} {2.0e8:11.5e} {3.5:9.2e} {1:d}\n"
    expected += "\n"
    assert out.getvalue() == expected


@pytest.mark.parametrize(("atomic_number", "ion_stage"), sorted(readhillierdata.bare_nuclei))
def test_readhillierdata_bare_nucleus_has_one_state(atomic_number, ion_stage):
    """The placeholder level of H II and He III has g = 1. ARTIS divides the Saha ratio of the ion below by it."""
    ionization_energy_ev, dflevels, dftransitions = readhillierdata.read_levels_and_transitions(
        atomic_number, ion_stage, io.StringIO()
    )
    assert ionization_energy_ev == 0.0
    assert dflevels["g"].to_list() == [1.0]
    assert dftransitions.is_empty()


def test_get_level_valence_n_glued_digit_runs():
    """A digit run after an orbital letter splits into a count and an n by one rule.

    The count must fit the shell before it, the n must not start with 0, and the valence orbital
    must have l < n. A two-digit run that fails the rule is a two-digit n. A three-digit run
    tries a two-digit count first and a one-digit count second. The ADAS parser took the first digit alone as the
    count, so 4f145d gave n = 45. The Kurucz parser always split a three-digit run as 2 + 1, so
    s210d gave n = 0.
    """
    assert readadasdata.get_level_valence_n("4f145d_2De[3/2]_id=1") == 5
    assert readadasdata.get_level_valence_n("4f146s_2Se[1/2]_id=2") == 6
    assert readadasdata.get_level_valence_n("5s210d_2De[3/2]_id=3") == 10
    assert readadasdata.get_level_valence_n("3d104s_2Se[1/2]_id=4") == 4
    assert readadasdata.get_level_valence_n("3d24s_x") == 4
    assert readadasdata.get_level_valence_n("5s10d_x") == 10

    assert readkuruczdata.get_level_valence_n("s210d 2D,enpercm=1.0,j=0.5") == 10
    assert readkuruczdata.get_level_valence_n("f125d 2D,enpercm=1.0,j=0.5") == 5
    assert readkuruczdata.get_level_valence_n("s25p 3P,enpercm=1.0,j=0.0") == 5
    assert readkuruczdata.get_level_valence_n("s10d 1D,enpercm=1.0,j=2.0") == 10
    assert readkuruczdata.get_level_valence_n("p610s 2S,enpercm=1.0,j=0.5") == 10


def test_readdreamdata_rejects_an_unknown_level_type():
    """A level type other than (o) or (e) fails, and does not become even parity."""
    from artisatomic import readdreamdata

    row = {"Lower_Level": 0, "Lower_Type": "(o)", "Lower_g": 1}
    assert readdreamdata.energytuplefromrow(row, "Lower").parity == 1
    with pytest.raises(ValueError, match=r"level type '\(x\)'"):
        readdreamdata.energytuplefromrow({**row, "Lower_Type": "(x)"}, "Lower")


def test_groundstatesonlynist_names_a_missing_ion():
    """An ion that the NIST ground-state table lacks fails with the ion in the message."""
    from artisatomic import groundstatesonlynist

    with pytest.raises(ValueError, match="no row for Z=1 ion_stage 1"):
        groundstatesonlynist.read_ground_levels(1, 1, io.StringIO())


def test_photfilereader_short_block_and_unknown_type(tmp_path):
    """The reader stores a short tabulated block as read, and an unknown type does not clear the next block's name.

    Both cases have no blank line between the blocks. The reader used to fill a short block with
    zero rows up to the declared count, which the downsample then read as sorted energies. It
    also used to clear the name of the block after an unknown type on that block's own
    "!Configuration name" line.
    """
    from artisatomic.readhillierdata import PhotFileReader

    header = (
        "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
        "3                                       !Number of energy levels\n"
        "2.0D0                                   !Screened nuclear charge\n"
        "5s2_5p6_1Se                             !Final state in ion\n"
        "Megabarns                               !Cross-section unit\n"
        "False                                   !Split J levels\n"
    )
    body = (
        "A                                       !Configuration name\n"
        "10                                      !Type of cross-section\n"
        "2                                       !Number of cross-section points\n"
        "1.0\n2.0\n"
        "B                                       !Configuration name\n"
        "20                                      !Type of cross-section\n"
        "3                                       !Number of cross-section points\n"
        "1.0 2.0\n1.5 1.0\n"
        "C                                       !Configuration name\n"
        "20                                      !Type of cross-section\n"
        "2                                       !Number of cross-section points\n"
        "1.0 4.0\n1.5 3.0\n"
        "D                                       !Configuration name\n"
        "22                                      !Type of cross-section\n"
        "2                                       !Number of cross-section points\n"
        "1.0 4.0\n1.5 3.0\n"
    )
    photfile = tmp_path / "phot_test"
    photfile.write_text(header + body)

    flog = io.StringIO()
    levelindices = {"A": 0, "B": 1, "C": 2, "D": 3}
    reader = PhotFileReader(56, 2, 1, [911.0, 455.5, 300.0, 250.0], levelindices, levelindices, flog)
    reader.read_file(0, photfile, photfile.name)

    # CMFGEN has no branch for type 22 (Sc II), so its table gives no cross section
    assert reader.unknown_phixs_types == [10, 22]
    assert reader.phixs_type_levels[22] == {"D"}
    assert reader.phixs_type_levels[10] == {"A"}
    assert reader.phixs_type_levels[20] == {"B", "C"}
    assert set(reader.phixstables[0]) == {"B", "C"}
    # the short block keeps its two rows, and the log says so. The file gives the energy as a
    # multiple of the level's threshold, and the table holds it in Rydberg.
    threshold_b = hc_in_ev_angstrom / 455.5 / ryd_to_ev
    assert reader.phixstables[0]["B"].shape == (2, 2)
    assert reader.phixstables[0]["B"][:, 0].tolist() == pytest.approx([1.0 * threshold_b, 1.5 * threshold_b])
    assert reader.phixstables[0]["B"][:, 1].tolist() == [2.0, 1.0]
    assert "B declares 3 cross section rows but the block ends after 2" in flog.getvalue()
    assert reader.phixstables[0]["C"].shape == (2, 2)
    assert reader.phixstables[0]["C"][:, 1].tolist() == [4.0, 3.0]
    # the reader accepts the D exponent of the screened nuclear charge, and 2 matches the ion stage
    assert "screened nuclear charge" not in flog.getvalue()


@pytest.mark.parametrize(
    ("nextblock", "boundary"),
    [
        ("\n", "a blank line"),
        (
            (
                "C                                       !Configuration name\n"
                "1                                       !Type of cross-section\n"
                "3                                       !Number of cross-section points\n"
                "2.0\n1.0\n3.0\n"
            ),
            "the next block",
        ),
        (
            (
                "1                                       !Type of cross-section\n"
                "3                                       !Number of cross-section points\n"
            ),
            "a second type line of the same level",
        ),
        ("", "the end of the file"),
    ],
)
def test_photfilereader_rejects_an_incomplete_analytic_fit(tmp_path, nextblock, boundary):
    """A fit block that ends before its declared count of coefficients stops the run at each kind of boundary.

    The reader makes a table only when the count of a fit is complete. Without the check, a block
    with two of its three coefficients gives its level no table and no message.
    """
    from artisatomic.readhillierdata import PhotFileReader

    header = (
        "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
        "3                                       !Number of energy levels\n"
        "2.0D0                                   !Screened nuclear charge\n"
        "5s2_5p6_1Se                             !Final state in ion\n"
        "Megabarns                               !Cross-section unit\n"
        "False                                   !Split J levels\n"
    )
    groundblock = (
        "A                                       !Configuration name\n"
        "1                                       !Type of cross-section\n"
        "3                                       !Number of cross-section points\n"
        "2.0\n1.0\n3.0\n\n"
    )

    def excitedblock(coefficients: str) -> str:
        return (
            "B                                       !Configuration name\n"
            "1                                       !Type of cross-section\n"
            "3                                       !Number of cross-section points\n"
            f"{coefficients}"
        )

    def read(text: str) -> PhotFileReader:
        photfile = tmp_path / "phot_test"
        photfile.write_text(header + text, encoding="utf-8")
        levelindices = {"A": 0, "B": 1, "C": 2}
        reader = PhotFileReader(56, 2, 1, [911.0, 455.5, 300.0], levelindices, levelindices, io.StringIO())
        reader.read_file(0, photfile, photfile.name)
        return reader

    message = (
        r"Z=56, ion_stage=2, lowerlevel=B, crosssectiontype=1 in phot_test: the block declares 3 fit"
        r" coefficients but ends after 2"
    )
    with pytest.raises(ValueError, match=message):
        read(groundblock + excitedblock("2.0\n1.0\n") + nextblock)

    # the complete fit still gives a table at the same boundary
    reader = read(groundblock + excitedblock("2.0\n1.0\n3.0\n") + nextblock)
    assert {"A", "B"} <= set(reader.phixstables[0]), boundary


def test_photfilereader_accepts_a_fit_block_that_declares_one_zero(tmp_path):
    """Many CMFGEN files give a type 1 level one number, a zero, for no cross section. Such a block is complete."""
    from artisatomic.readhillierdata import PhotFileReader

    text = (
        "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
        "5s2_5p6_1Se                             !Final state in ion\n"
        "Megabarns                               !Cross-section unit\n"
        "False                                   !Split J levels\n"
        "A                                       !Configuration name\n"
        "1                                       !Type of cross-section\n"
        "1                                       !Number of cross-section points\n"
        "      0.00\n\n"
        "B                                       !Configuration name\n"
        "1                                       !Type of cross-section\n"
        "3                                       !Number of cross-section points\n"
        "2.0\n1.0\n3.0\n"
    )
    photfile = tmp_path / "phot_test"
    photfile.write_text(text, encoding="utf-8")
    levelindices = {"A": 0, "B": 1}
    reader = PhotFileReader(56, 2, 1, [911.0, 455.5], levelindices, levelindices, io.StringIO())
    reader.read_file(0, photfile, photfile.name)
    assert set(reader.phixstables[0]) == {"B"}

    # Types 1 and 7 give no cross section if the first number is zero. Such a block needs no
    # number of the next blocks, so it can also be the last block of the file.
    for crosssectiontype in (1, 7):
        zerolast = read_phot_blocks(
            tmp_path, phot_block("B", 1, 3, "2.0\n1.0\n3.0\n") + phot_block("A", crosssectiontype, 1, "      0.00\n")
        )
        assert set(zerolast.phixstables[0]) == {"B"}
        assert "WARNING" not in zerolast.flog.getvalue()


phot_type_line = "{} !Type of cross-section\n"
phot_count_line = "{} !Number of cross-section points\n"
phot_table_part = phot_type_line.format(21) + phot_count_line.format(3) + "1.0 2.0\n1.5 1.0\n2.0 0.5\n"
phot_fit_part = phot_type_line.format(1) + phot_count_line.format(3) + "2.0\n1.0\n3.0\n"
phot_other_table_part = phot_type_line.format(20) + phot_count_line.format(2) + "1.0 8.0\n3.0 4.0\n"
phot_short_fit_part = phot_type_line.format(1) + phot_count_line.format(3) + "2.0\n1.0\n"
phot_vy95_part = phot_type_line.format(9) + phot_count_line.format(8) + "1 0 20.0 10.0 1.0 2.0 4.0 1.0\n"


def read_phot_blocks(tmp_path, blocks: str, lambda_b: float = 455.5, flog=None):
    """Read a phot file with these level blocks, for an ion with the levels A and B. lambda_b is Lam(A) of B."""
    from artisatomic.readhillierdata import PhotFileReader

    header = (
        "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
        "5s2_5p6_1Se                             !Final state in ion\n"
        "Megabarns                               !Cross-section unit\n"
        "False                                   !Split J levels\n"
    )
    photfile = tmp_path / "phot_test"
    photfile.write_text(header + blocks, encoding="utf-8")
    levelindices = {"A": 0, "B": 1}
    reader = PhotFileReader(56, 2, 1, [911.0, lambda_b], levelindices, levelindices, flog or io.StringIO())
    reader.read_file(0, photfile, photfile.name)
    return reader


@pytest.mark.parametrize(
    ("firstpart", "secondpart", "error"),
    [
        (phot_table_part, phot_fit_part, None),
        (phot_table_part, phot_other_table_part, None),
        (phot_table_part, phot_count_line.format(2) + "1.0 8.0\n3.0 4.0\n", None),
        (phot_vy95_part, phot_fit_part, None),
        (phot_fit_part, phot_count_line.format(3) + "2.0\n1.0\n3.0\n", None),
        (phot_fit_part, phot_short_fit_part[:-4], None),
        (phot_short_fit_part, phot_table_part, "crosssectiontype=1 .* declares 3 .* ends after 2"),
        (phot_short_fit_part, phot_vy95_part, "crosssectiontype=1 .* declares 3 .* ends after 2"),
        (phot_short_fit_part, phot_count_line.format(3) + "2.0\n1.0\n3.0\n", "declares 3 .* ends after 2"),
    ],
)
def test_photfilereader_keeps_the_first_set_of_lines_of_a_level(tmp_path, firstpart, secondpart, error):
    """A level with a second type line or count line keeps its first set, as CMFGEN does, and the log says so.

    For each level, RDPHOT_GEN_V2 reads one type line, one count and that count of numbers. It then
    searches for the next level name. The first set must be complete, and the check of the first
    set must use the type of the first set.
    """
    blocks = "A !Configuration name\n" + phot_fit_part + "\nB !Configuration name\n" + firstpart
    if error is not None:
        with pytest.raises(ValueError, match=f"lowerlevel=B, {error}" if "type=" in error else error):
            read_phot_blocks(tmp_path, blocks + secondpart)
        return

    def table_of_b(reader) -> np.ndarray:
        # a fit of type 9 depends on the edge, so the reader keeps a table for each level of the name
        return reader.leveltables[0]["B", 1] if firstpart == phot_vy95_part else reader.phixstables[0]["B"]

    firstsetonly = read_phot_blocks(tmp_path, blocks)
    # a blank line does not end the level, so it does not change the result
    for separator in ("", "\n"):
        reader = read_phot_blocks(tmp_path, blocks + separator + secondpart)
        assert set(reader.phixstables[0]) == ({"A"} if firstpart == phot_vy95_part else {"A", "B"})
        assert np.array_equal(table_of_b(reader), table_of_b(firstsetonly))
        log = reader.flog.getvalue()
        assert log.count("WARNING: B in phot_test has a second '!") == 1
        assert "keeps the first set of the level and ignores the lines up to the next level" in log
        assert "more rows of numbers" not in log


@pytest.mark.parametrize(
    "markerlines",
    [
        phot_type_line.format(21) + phot_type_line.format(21) + phot_count_line.format(3),
        phot_type_line.format(21) + phot_count_line.format(3) + phot_count_line.format(3),
        phot_type_line.format(21) + phot_count_line.format(3) + "\n" + phot_type_line.format(21),
    ],
)
def test_photfilereader_stops_at_a_second_marker_line_before_the_numbers(tmp_path, markerlines):
    """A second type line or count line before the numbers stops the run, because the level has no first set to keep."""
    with pytest.raises(ValueError, match=r"B in phot_test has a second '!.*' line before the numbers of its first set"):
        read_phot_blocks(
            tmp_path, phot_ground_block + "B !Configuration name\n" + markerlines + "1.0 2.0\n1.5 1.0\n2.0 0.5\n"
        )


def test_photfilereader_ignores_a_second_set_after_a_type_that_it_does_not_evaluate(tmp_path):
    """A second set after a block of an unknown type gives no table, and the warning names the level."""
    blocks = phot_ground_block + phot_block("B", 22, 2, "1.0 8.0\n3.0 4.0\n") + phot_fit_part
    reader = read_phot_blocks(tmp_path, blocks)
    assert set(reader.phixstables[0]) == {"A"}
    assert dict(reader.phixs_type_levels) == {1: {"A"}, 22: {"B"}}
    assert "WARNING: B in phot_test has a second '!Type of cross-section' line" in reader.flog.getvalue()


def test_photfilereader_reads_a_block_with_blank_lines(tmp_path):
    """CMFGEN skips a blank line after each marker line and between the numbers of a fit, and so does the reader."""
    fit_without_blank_lines = read_phot_blocks(tmp_path, phot_block("B", 1, 3, "2.0\n1.0\n3.0\n"))
    blocks = "\n".join(
        ["B !Configuration name\n", phot_type_line.format(1), phot_count_line.format(3), "2.0\n", "1.0\n3.0\n"]
    )
    fit = read_phot_blocks(tmp_path, blocks)
    assert np.array_equal(fit.phixstables[0]["B"], fit_without_blank_lines.phixstables[0]["B"])

    blocks = "\n".join(
        ["B !Configuration name\n", phot_type_line.format(20), phot_count_line.format(2), "1.0 8.0\n3.0 4.0\n"]
    )
    assert read_phot_blocks(tmp_path, blocks).phixstables[0]["B"][:, 1].tolist() == [8.0, 4.0]


def test_photfilereader_gives_the_comment_block_no_warning_about_a_level_that_is_not_in_the_output(tmp_path):
    """The log file gets a warning about a level that the oscillator file lacks, and the comment block does not."""

    def read(levelname: str) -> tuple[str, str]:
        stream = io.StringIO()
        flog = IonLog(stream, {"adata": [], "transitiondata": [], "phixsdata": []})
        blocks = phot_ground_block + phot_block(levelname, 1, 3, "2.0\n1.0\n3.0\n4.0\n") + phot_fit_part
        read_phot_blocks(tmp_path, blocks, flog=flog)
        return stream.getvalue(), "\n".join(flog.comments["phixsdata"])

    for levelname, in_comment_block in (("B", True), ("X", False)):
        log, comments = read(levelname)
        for text in (
            f"{levelname} in phot_test declares a count of 3 for cross section type 1. The block has more rows",
            f"{levelname} in phot_test has a second '!Type of cross-section' line",
        ):
            assert text in log
            assert (text in comments) == in_comment_block


def test_photfilereader_accepts_a_count_line_before_the_type_line(tmp_path):
    """A count line before the type line of its level keeps its count, also with no blank line before the block."""
    reversedpart = phot_count_line.format(3) + phot_type_line.format(1)
    blocks = "A !Configuration name\n" + phot_fit_part + "B !Configuration name\n" + reversedpart
    assert set(read_phot_blocks(tmp_path, blocks + "2.0\n1.0\n3.0\n").phixstables[0]) == {"A", "B"}
    with pytest.raises(ValueError, match=r"lowerlevel=B, crosssectiontype=1 .* declares 3 .* ends after 2"):
        read_phot_blocks(tmp_path, blocks + "2.0\n1.0\n")

    # CMFGEN reads the count after the type line, so a count line there replaces the first one
    table = phot_count_line.format(9) + phot_type_line.format(21) + phot_count_line.format(2) + "1.0 2.0\n1.5 1.0\n"
    reader = read_phot_blocks(tmp_path, "B !Configuration name\n" + table + "\n")
    assert reader.phixstables[0]["B"][:, 1].tolist() == [2.0, 1.0]
    assert "WARNING" not in reader.flog.getvalue()


def test_photfilereader_accepts_a_type_0_block_with_two_numbers_on_its_row(tmp_path):
    """A type 0 block gives no table, so the count check does not apply to it.

    CARB/II/14jul98/c2phot_a.dat gives the level 2p2p2p4So a type 0 block with the row "0 0D0".
    """
    blocks = (
        "A !Configuration name\n"
        + phot_type_line.format(0)
        + phot_count_line.format(1)
        + "      0      0D0\n\nB !Configuration name\n"
        + phot_fit_part
    )
    reader = read_phot_blocks(tmp_path, blocks)
    assert set(reader.phixstables[0]) == {"B"}
    assert reader.phixs_type_levels[0] == {"A"}

    # CMFGEN gives no cross section for type 0, whatever number the block holds
    reader = read_phot_blocks(tmp_path, phot_block("A", 0, 1, "2.5\n") + phot_block("B", 1, 3, "2.0\n1.0\n3.0\n"))
    assert set(reader.phixstables[0]) == {"B"}
    assert "WARNING: A in phot_test gives the number 2.5 for cross section type 0." in reader.flog.getvalue()


def phot_block(name: str, crosssectiontype: int, count: int, rows: str) -> str:
    """Give the lines of one level block of a phot file, with a blank line after it."""
    return (
        f"{name} !Configuration name\n"
        + phot_type_line.format(crosssectiontype)
        + phot_count_line.format(count)
        + rows
        + "\n"
    )


phot_ground_block = phot_block("A", 1, 3, "2.0\n1.0\n3.0\n")
phot_vy95_row = "1 0 20.0 10.0 1.0 2.0 4.0 1.0\n"


@pytest.mark.parametrize(
    ("nextblocks", "othernumbers"),
    [
        # as in CARB/II/19apr23/phot_data_B, where the next two blocks each give a zero
        (phot_block("C", 1, 1, "0.0\n") + phot_block("D", 1, 1, "0.0\n"), [0.0, 0.0]),
        # the numbers come from the next blocks in file order, for each type and each level
        (phot_block("C", 2, 3, "3.0\n1.0\n2.0\n"), [3.0, 1.0]),
        (phot_block("C", 0, 1, "0.0\n") + phot_block("D", 9, 8, phot_vy95_row), [0.0, 1.0]),
        # CMFGEN takes only the declared count of numbers of a block, and it ignores the rest of the line
        (phot_block("C", 1, 1, "3.0 (guess)\n9.0\n") + phot_block("D", 1, 2, "2.0\n1.0\n"), [3.0, 2.0]),
        # CMFGEN skips a blank line between the type line and the count
        (
            "C !Configuration name\n" + phot_type_line.format(1) + "\n" + phot_count_line.format(2) + "3.0\n2.0\n",
            [3.0, 2.0],
        ),
    ],
)
def test_photfilereader_takes_the_missing_numbers_of_a_fit_from_the_next_blocks(tmp_path, nextblocks, othernumbers):
    """A fit block with fewer numbers than its type takes the other numbers from the next blocks, as CMFGEN does.

    RDPHOT_GEN_V2 stores the numbers of all blocks in one array, and SUB_PHOT_GEN reads a fit from
    the position of its block. CARB/II/19apr23/phot_data_B gives the type 1 level
    2s_2p(3Po)3p_2Pe the count 1 and the number 1.0.
    """
    from artisatomic.readhillierdata import get_seaton_phixstable

    reader = read_phot_blocks(tmp_path, phot_ground_block + phot_block("B", 1, 1, "1.0\n") + nextblocks)
    assert np.array_equal(reader.phixstables[0]["B"], get_seaton_phixstable(455.5, 1.0, *othernumbers))
    assert (
        "WARNING: B in phot_test declares a count of 1 for cross section type 1, which takes 3 numbers. The reader"
        f" takes the other numbers ({othernumbers[0]:g}, {othernumbers[1]:g}) from the next blocks of the file, as"
        " CMFGEN does."
    ) in reader.flog.getvalue()


@pytest.mark.parametrize(
    ("nextblocks", "error"),
    [
        (phot_block("C", 1, 1, "0.0\n"), "the file ends before them"),
        (phot_block("C", 20, 2, "1.0 2.0\n1.5 1.0\n"), "the next one is a table of type 20"),
        (phot_block("C", 22, 2, "1.0 2.0\n1.5 1.0\n"), "the next one is a table of type 22"),
        (
            phot_block("C", 1, 1, "0.0\n") + phot_block("D", 21, 2, "1.0 2.0\n1.5 1.0\n"),
            "the next one is a table of type 21",
        ),
        (phot_block("C", 1, 1, "none\n"), "'none' there is not a number"),
    ],
)
def test_photfilereader_stops_where_the_missing_numbers_of_a_fit_are_not_in_the_fits_of_the_file(
    tmp_path, nextblocks, error
):
    """The reader stops if CMFGEN takes the missing numbers of a fit from a table or from the next file.

    CMFGEN can smooth a table as it reads it, so the numbers of a table can change. This reader
    reads one file at a time, and not the next file of the ion.
    """
    with pytest.raises(
        ValueError,
        match=(
            "B in phot_test declares a count of 1 for cross section type 1, which takes 3 numbers. CMFGEN takes the"
            f" other numbers from the next blocks, but .*{error}"
        ),
    ):
        read_phot_blocks(tmp_path, phot_ground_block + phot_block("B", 1, 1, "1.0\n") + nextblocks)


@pytest.mark.parametrize(
    ("crosssectiontype", "numbers"),
    [
        (1, [2.0, 1.0, 3.0]),
        (2, [4.0, 1.0, 2.0]),
        (3, [5.0, 4.0]),
        (4, [2.0, 1.0, 0.5, 0.25, 0.1, 0.2]),
        # only types 1 and 7 give no cross section for a first number of zero
        (5, [0.0, 0.5, 0.25, 0.1, 0.2]),
        (6, [0.0, -1.0, 0.5, 0.25, 1.0, 0.5, -2.0]),
        (7, [2.0, 1.0, 3.0, 0.1]),
        (8, [4.0, 1.0, 2.0, 0.1]),
    ],
)
def test_photfilereader_takes_the_count_of_numbers_of_each_fit_type(tmp_path, crosssectiontype, numbers):
    """A block with one number takes the other numbers of its type, and gives the table of the complete block."""

    def table_of_b(reader) -> np.ndarray:
        return {**reader.phixstables[0], **{name: table for (name, _), table in reader.leveltables[0].items()}}["B"]

    def rows(values: list[float]) -> str:
        return "".join(f"{value}\n" for value in values)

    complete = read_phot_blocks(tmp_path, phot_block("B", crosssectiontype, len(numbers), rows(numbers)))
    assert "WARNING" not in complete.flog.getvalue()
    # the block C has a number more than B needs
    blocks = phot_block("B", crosssectiontype, 1, rows(numbers[:1])) + phot_block(
        "C", 1, 9, rows([*numbers[1:], *[7.0] * 9])
    )
    short = read_phot_blocks(tmp_path, blocks)
    assert np.array_equal(table_of_b(short), table_of_b(complete))
    assert f"which takes {len(numbers)} numbers." in short.flog.getvalue()


def test_photfilereader_does_not_report_the_eighth_number_of_type_6(tmp_path):
    """Each type 6 block of He I gives eight numbers. CMFGEN reads seven, and the log does not report that count."""
    sevenrows = "0.0\n-1.0\n0.5\n0.25\n1.0\n0.5\n-2.0\n"
    seven = read_phot_blocks(tmp_path, phot_block("B", 6, 7, sevenrows))
    eight = read_phot_blocks(tmp_path, phot_block("B", 6, 8, sevenrows + "4.0\n"))
    assert np.array_equal(seven.phixstables[0]["B"], eight.phixstables[0]["B"])
    assert "WARNING" not in eight.flog.getvalue()


def test_photfilereader_takes_no_number_of_the_next_blocks_for_a_level_with_no_table(tmp_path):
    """A short fit block of a level that can get no table does not stop the run at the end of the file."""
    # the oscillator file does not have the level X, and the log has no line about the numbers of its fits
    blocks = phot_ground_block + phot_block("X", 3, 3, "5\n4\n4\n") + phot_block("X", 1, 1, "1.0\n")
    reader = read_phot_blocks(tmp_path, blocks)
    assert set(reader.phixstables[0]) == {"A"}
    assert "WARNING" not in reader.flog.getvalue()
    for crosssectiontype in (1, 2):
        block = phot_block("B", crosssectiontype, 1, "1.0\n")
        reader = read_phot_blocks(tmp_path, phot_ground_block + block, lambda_b=0.0)
        assert set(reader.phixstables[0]) == {"A"}
        assert not reader.leveltables[0]
        assert list(reader.levels_without_edge) == ["B"]


def test_photfilereader_converts_the_numbers_of_a_hydrogenic_fit_as_cmfgen_does(tmp_path):
    """CMFGEN rounds n, l_start and l_end of types 2 and 8, and it cuts off the fraction of n of type 3."""

    def table_of_b(crosssectiontype: int, numbers: str) -> np.ndarray:
        block = phot_block("B", crosssectiontype, len(numbers.split()), numbers.replace(" ", "\n") + "\n")
        return read_phot_blocks(tmp_path, block).leveltables[0]["B", 1]

    # NINT rounds a half away from zero, so 0.5 gives 1 and 2.5 gives 3
    assert np.array_equal(table_of_b(2, "3.7 0.5 2.5"), table_of_b(2, "4 1 3"))
    assert np.array_equal(table_of_b(8, "3.7 0.5 2.5 0.1"), table_of_b(8, "4 1 3 0.1"))
    assert np.array_equal(table_of_b(3, "5 30.7"), table_of_b(3, "5 30"))
    assert [readhillierdata.fortran_nint(value) for value in (-2.5, -0.4, 0.0, 1.49)] == [-3, 0, 0, 1]


@pytest.mark.parametrize(("crosssectiontype", "numbers"), [(2, "4\n1\n3\n"), (3, "5\n4\n"), (8, "4\n1\n3\n0.1\n")])
def test_photfilereader_reads_the_hydrogenic_tables_before_it_compares_n(
    tmp_path, monkeypatch, crosssectiontype, numbers
):
    """The first hydrogenic fit of a run reads the hydrogenic tables, because their largest n is -1 before that."""
    monkeypatch.setattr(readhillierdata, "max_hyd_l_n", -1)
    monkeypatch.setattr(readhillierdata, "max_hyd_gaunt_n", -1)
    reader = read_phot_blocks(tmp_path, phot_block("B", crosssectiontype, numbers.count("\n"), numbers))
    assert list(reader.leveltables[0]) == [("B", 1)]
    assert "above the largest n" not in reader.flog.getvalue()


def test_photfilereader_gives_no_table_for_an_empty_range_of_l(tmp_path):
    """A type 2 or type 8 block with l_end below l_start gives no table, because the sum over l in CMFGEN is empty."""
    for crosssectiontype, numbers in ((2, "3\n2\n0\n"), (8, "3\n2\n0\n5.53\n")):
        blocks = phot_ground_block + phot_block("B", crosssectiontype, numbers.count("\n"), numbers)
        reader = read_phot_blocks(tmp_path, blocks)
        assert set(reader.phixstables[0]) == {"A"}
        assert not reader.leveltables[0]
        assert "WARNING: l_end = 0 of B in phot_test is below l_start = 2" in reader.flog.getvalue()


def test_photfilereader_ignores_the_rows_after_the_declared_count(tmp_path):
    """A fit block takes its declared count of numbers and ignores the rows after them, as CMFGEN does.

    FLU/II/tst/phot_data_b declares a count of 1 for the type 1 level 2s2_2p4_1Se and gives the rows
    3.0, 0.0 and 3.0. CMFGEN takes 3.0, and the next two blocks give the other two numbers. A blank
    line and the next level name both end the block, and the log gets one line for the block.
    """
    from artisatomic.readhillierdata import get_seaton_phixstable

    blocks = (
        phot_ground_block
        + phot_block("B", 1, 1, "3.0\n0.0\n3.0\n")
        + phot_block("C", 1, 1, "0.0\n")
        + phot_block("D", 1, 1, "0.0\n")
    )
    reader = read_phot_blocks(tmp_path, blocks)
    assert np.array_equal(reader.phixstables[0]["B"], get_seaton_phixstable(455.5, 3.0, 0.0, 0.0))
    log = reader.flog.getvalue()
    message = (
        "WARNING: B in phot_test declares a count of 1 for cross section type 1. The block has more rows of numbers"
        " than that count (2 more). The reader ignores them, as CMFGEN does."
    )
    assert message in log
    assert log.count("more rows of numbers than that count") == 1
    assert "takes the other numbers (0, 0) from the next blocks of the file" in log


def test_photfilereader_uses_the_first_numbers_of_a_fit_block_with_more_numbers_than_its_type(tmp_path):
    """A fit block with more numbers than its type gives the first numbers to the fit, as CMFGEN does.

    CA/XI/19apr23/phot_data_A gives the type 3 levels 2s2_2p5_5g_1Ho and 2s2_2p5_5g_3Ho the numbers
    5, 4 and 4. CMFGEN uses the scale 5 and n = 4, and it ignores the third number.
    """
    from artisatomic.readhillierdata import get_hydrogenic_n_phixstable

    reader = read_phot_blocks(tmp_path, phot_ground_block + phot_block("B", 3, 3, "5\n4\n4\n"))
    expected = get_hydrogenic_n_phixstable(455.5, 4)
    expected[:, 1] *= 5
    # type 3 depends on the edge, so the reader keeps a table for each level of the name
    assert np.array_equal(reader.leveltables[0]["B", 1], expected)
    assert (
        "WARNING: B in phot_test declares a count of 3 for cross section type 3, which takes 2 numbers. The reader"
        " uses the first 2 numbers and ignores the others, as CMFGEN does."
    ) in reader.flog.getvalue()


def test_photfilereader_reads_the_type_3_blocks_of_ca_xi_with_three_numbers():
    """The two Ca XI levels with the numbers 5, 4 and 4 for type 3 get the CMFGEN table, and the log names each level.

    No checksum set has Ca XI, so this test reads the real file. The reader knows only the two
    levels, so it reads no other fit of the file.
    """
    from artisatomic.readhillierdata import get_hydrogenic_n_phixstable
    from artisatomic.readhillierdata import PhotFileReader

    cmfgen_corpus_or_skip()
    folder = Path(readhillierdata.hillier_ion_folder(20, 11)) / readhillierdata.ions_data[20, 11].folder
    levelindices = {"2s2_2p5_5g_1Ho": 0, "2s2_2p5_5g_3Ho": 1}
    lambdaangstroms = [187.9, 199.1]
    flog = io.StringIO()
    reader = PhotFileReader(20, 11, 1, lambdaangstroms, levelindices, levelindices, flog)
    with contextlib.redirect_stdout(io.StringIO()):
        reader.read_file(0, folder / "phot_data_A", "phot_data_A")
    for levelname, levelindex in levelindices.items():
        expected = get_hydrogenic_n_phixstable(lambdaangstroms[levelindex], 4)
        expected[:, 1] *= 5
        assert np.array_equal(reader.leveltables[0][levelname, levelindex], expected)
        assert (
            f"WARNING: {levelname} in phot_data_A declares a count of 3 for cross section type 3, which takes 2"
            " numbers."
        ) in flog.getvalue()


def test_photfilereader_reads_the_declared_rows_of_a_type_9_block(tmp_path):
    """A type 9 block takes its declared count of numbers, which must be a multiple of 8, as in CMFGEN."""
    onerow = read_phot_blocks(tmp_path, phot_ground_block + phot_block("B", 9, 8, phot_vy95_row))
    tworows = read_phot_blocks(
        tmp_path, phot_ground_block + phot_block("B", 9, 8, phot_vy95_row + "1 1 30.0 10.0 1.0 2.0 4.0 1.0\n")
    )
    assert np.array_equal(tworows.leveltables[0]["B", 1], onerow.leveltables[0]["B", 1])
    assert "rows of numbers than that count (1 more)" in tworows.flog.getvalue()

    with pytest.raises(
        ValueError, match="B in phot_test declares a count of 12 for cross section type 9, which is not a multiple of 8"
    ):
        read_phot_blocks(tmp_path, phot_ground_block + phot_block("B", 9, 12, phot_vy95_row))


def test_photfilereader_excitation_energy_units(tmp_path):
    """The reader converts the excitation energy of the target, in either unit, and shifts the edge.

    The first phot file of an ion is CMFGEN's photoionisation route 1, and that route always has
    an excitation energy of zero (rdphot_gen_v2.f line 282). The reader therefore discards the
    header value of the first file. NIT/I/19apr23/phot_data_A writes 88.89 there, and CMFGEN
    reads none of it.

    A later file resolves the energy from the levels of the ion above, and the header value is
    the fallback. CMFGEN has no oscillator file for Ba III, so this Ba II file takes the fallback
    and logs it. The header value is in cm^-1 above 10 and in 10^15 Hz below it. The C II
    19apr23 phot_data_B file writes 52419.42 (cm^-1) and the O I one writes 0.804D0 (10^15 Hz).
    """
    from artisatomic.readhillierdata import excitation_energy_ev_of_header_value
    from artisatomic.readhillierdata import PhotFileReader

    assert excitation_energy_ev_of_header_value("52419.42") == pytest.approx(52419.42 * hc_in_ev_cm)
    assert excitation_energy_ev_of_header_value("0.804D0") == pytest.approx(0.804e15 * h_in_ev_seconds)
    assert excitation_energy_ev_of_header_value("0.0D0") == 0.0

    def read_one_file(excitationline: str, filenum: int = 1) -> tuple[PhotFileReader, str]:
        header = (
            "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
            "1                                       !Number of energy levels\n"
            "2.0D0                                   !Screened nuclear charge\n"
            "5s2_5p6_1Se                             !Final state in ion\n"
            f"{excitationline}"
            "Megabarns                               !Cross-section unit\n"
            "False                                   !Split J levels\n"
        )
        body = (
            "A                                       !Configuration name\n"
            "20                                      !Type of cross-section\n"
            "2                                       !Number of cross-section points\n"
            "1.0 4.0\n2.0 1.0\n\n"
        )
        photfile = tmp_path / "phot_test"
        photfile.write_text(header + body)
        flog = io.StringIO()
        reader = PhotFileReader(56, 2, 2, [911.0], {"A": 0}, {"A": 0}, flog)
        reader.read_file(filenum, photfile, photfile.name)
        # the level block resolved the energy, so the sentinel of an unresolved file is gone
        assert reader.excitation_energy_ev is not None
        return reader, flog.getvalue()

    # no excitation line at all, so the edge is the level's own threshold wavelength
    plain, plainlog = read_one_file("")
    assert plain.excitation_energy_ev == 0.0
    assert plain.edge_lambda_angstrom() == 911.0
    assert "CMFGEN has no oscillator file for the ion above" in plainlog

    # the first file of an ion is route 1, so the reader discards a non-zero header value there
    firstfile, firstfilelog = read_one_file(
        "88.89                                   !Excitation energy of final state\n", filenum=0
    )
    assert firstfile.excitation_energy_ev == 0.0
    assert firstfile.edge_lambda_angstrom() == 911.0
    assert "the ion above" not in firstfilelog
    assert firstfile.phixstables[0]["A"][:, 0].tolist() == pytest.approx(
        [hc_in_ev_angstrom / 911.0 / ryd_to_ev, 2.0 * hc_in_ev_angstrom / 911.0 / ryd_to_ev]
    )

    gs_threshold_ev = hc_in_ev_angstrom / 911.0
    for excitationline, expected_ev in (
        ("52419.42                                !Excitation energy of final state\n", 52419.42 * hc_in_ev_cm),
        ("0.804D0                                 !Excitation energy of final state\n", 0.804e15 * h_in_ev_seconds),
        (
            "6.51014                                 !Excitation energy of final state (10^15 Hz)\n",
            6.51014e15 * h_in_ev_seconds,
        ),
    ):
        reader, log = read_one_file(excitationline)
        assert reader.excitation_energy_ev == pytest.approx(expected_ev)
        assert "CMFGEN has no oscillator file for the ion above" in log
        # the fits take the edge of the route, which is the ground-state edge plus the excitation
        assert reader.edge_lambda_angstrom() == pytest.approx(hc_in_ev_angstrom / (gs_threshold_ev + expected_ev))
        # the first column of a tabulated block is a multiple of that edge, not of the level's own
        expected_ryd = (gs_threshold_ev + expected_ev) / ryd_to_ev
        assert reader.phixstables[1]["A"][:, 0].tolist() == pytest.approx([expected_ryd, 2.0 * expected_ryd])


def test_photfilereader_negative_threshold_wavelength(tmp_path):
    """A level with a negative Lam(A) gets a table only where the excitation energy lifts its edge.

    CMFGEN writes a negative Lam(A) for a level above the ionisation limit. The edge of a route
    is EDGE = GS_EDGE + EXC_FREQ, and the reader keeps the sign of GS_EDGE. Route 1 has
    EXC_FREQ = 0, so such a level has an edge of GS_EDGE, which is below zero. A later route
    gives it the edge EXC_FREQ - |GS_EDGE|, which is above zero for a high enough target. An edge
    of zero or below needs a division by a negative edge, so the reader stores no table and
    counts the level in the summary of the file.
    """
    from artisatomic.readhillierdata import PhotFileReader

    def read_one_file(filenum: int) -> tuple[PhotFileReader, str]:
        header = (
            "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
            "1                                       !Number of energy levels\n"
            "2.0D0                                   !Screened nuclear charge\n"
            "5s2_5p6_1Se                             !Final state in ion\n"
            "200000.0                                !Excitation energy of final state\n"
            "Megabarns                               !Cross-section unit\n"
            "False                                   !Split J levels\n"
        )
        body = (
            "A                                       !Configuration name\n"
            "20                                      !Type of cross-section\n"
            "2                                       !Number of cross-section points\n"
            "1.0 4.0\n2.0 1.0\n\n"
        )
        photfile = tmp_path / "phot_test"
        photfile.write_text(header + body)
        flog = io.StringIO()
        # CMFGEN has no oscillator file for Ba III, so the reader takes the header value
        reader = PhotFileReader(56, 2, 2, [-911.0], {"A": 0}, {"A": 0}, flog)
        reader.read_file(filenum, photfile, photfile.name)
        return reader, flog.getvalue()

    gs_edge_ev = hc_in_ev_angstrom / -911.0
    excitation_ev = 200000.0 * hc_in_ev_cm
    assert gs_edge_ev < 0.0 < excitation_ev + gs_edge_ev

    # a later route, whose excitation energy is above the size of the negative ground-state edge
    later, laterlog = read_one_file(1)
    assert not later.levels_without_edge
    assert "threshold energy of zero or below" not in laterlog
    edge_ev = float(later.phixstables[1]["A"][0, 0]) * ryd_to_ev
    assert edge_ev == pytest.approx(excitation_ev + gs_edge_ev)
    # the literal edge in eV, so a lost sign of Lam(A) fails here
    assert edge_ev == pytest.approx(11.18716, abs=1e-5)
    assert later.edge_lambda_angstrom() == pytest.approx(1108.2725, abs=1e-4)
    assert float(later.phixstables[1]["A"][1, 0]) == pytest.approx(2.0 * edge_ev / ryd_to_ev)
    assert later.phixstables[1]["A"][:, 1].tolist() == [4.0, 1.0]

    # the first file of the ion is route 1, whose excitation energy is zero
    first, firstlog = read_one_file(0)
    assert first.excitation_energy_ev == 0.0
    assert not first.phixstables[0]
    assert list(first.levels_without_edge) == ["A"]
    # the guard itself, which the reader calls at the start of every block of the level
    assert first.edge_lambda_angstrom() is None
    assert "1 level names of phot_test have a threshold energy of zero or below" in firstlog
    assert "The first is A." in firstlog


def test_readhillierdata_get_level_valence_n():
    """The last orbital of a CMFGEN configuration gives n; a merged shell gives its n; no orbital gives None."""
    assert readhillierdata.get_level_valence_n("2s2_2p3(4So)3p_5Pe[1]") == 3
    assert readhillierdata.get_level_valence_n("3d6(5D)4s_a6De[9/2]") == 4
    assert readhillierdata.get_level_valence_n("2s2_18w_2W") == 18
    assert readhillierdata.get_level_valence_n("3d5(4D)4po[3]") == 4
    # the seniority digit and parity letter of a term are not an orbital
    assert readhillierdata.get_level_valence_n("3d7_a2D2e[5/2]") == 3
    assert readhillierdata.get_level_valence_n("3d5_4s2_2F1e[5/2]") == 4
    # two orbitals with no separator: the digits of the second start with the count of the first
    assert readhillierdata.get_level_valence_n("3p63d2De[3/2]") == 3  # Fe VIII, 3p6 3d
    assert readhillierdata.get_level_valence_n("3p69s2Se[1/2]") == 9
    assert readhillierdata.get_level_valence_n("3s2_3p510s_3Po") == 10  # Ca III, 3p5 10s
    assert readhillierdata.get_level_valence_n("3d5(6S)4s24p_y7Po[2]") == 4  # Fe I, 4s2 4p
    assert readhillierdata.get_level_valence_n("3d104s_2Se") == 4
    # a name gives no count of 1, so these digits are an n of two digits
    assert readhillierdata.get_level_valence_n("2s11s3Se") == 11  # C III, 2s 11s
    assert readhillierdata.get_level_valence_n("4s12s1Se") == 12  # Ca I, 4s 12s
    assert readhillierdata.get_level_valence_n("2s2_2p_10d_3Fo") == 10
    # the n that remains must be above the l of the orbital. w is l = 17, so this is 2s 22w and not 2s2 2w
    assert readhillierdata.get_level_valence_n("2s22w3W") == 22  # C III
    # the n that remains must not be below the n of the first orbital: 3s 21s, and not 3s2 1s
    assert readhillierdata.get_level_valence_n("3s21s1Se") == 21
    # an orbital can follow a term letter, but a seniority digit with the odd parity letter is not an orbital
    assert readhillierdata.get_level_valence_n("4s5P5s_6Pe[7/2]") == 5  # Co I
    assert readhillierdata.get_level_valence_n("3d7_a2D2o[5/2]") == 3
    assert readhillierdata.get_level_valence_n("1___") is None
    assert readhillierdata.get_level_valence_n("8SNG") is None


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_cmfgen_fit_reaches_the_end_of_a_wide_output_grid(interpolation):
    """An analytic fit must be the fit itself up to the last point that the downsample reads.

    Above the end of a table, the downsample continues the table as nu^-3. The ground level of
    K III (POT/III/19apr23/phot_data_A) has a type 1 fit that falls as nu^-2. The table of the
    default grid ends at 20.96 times the threshold. With 401 points and a step of 0.1, its output
    at 40 times the threshold is 47% low.
    """
    lambda_angstrom = 270.6
    sigmat, beta, s = 1.4382, 1.0, 2.0
    threshold_ryd = hc_in_ev_angstrom / lambda_angstrom / ryd_to_ev
    nphixspoints, phixsnuincrement = 401, 0.1
    xgrid = output_xgrid(nphixspoints, phixsnuincrement)
    grid_end = float(xgrid[-1] if interpolation == "classic" else xgrid[-2])

    table = readhillierdata.get_seaton_phixstable(lambda_angstrom, sigmat, beta, s, grid_end=grid_end)
    assert table[-1, 0] / table[0, 0] >= grid_end
    # the count of points grows with the logarithm of the end of the grid, and not with the end
    assert len(readhillierdata.fit_energy_grid(1e8)) < 10000
    assert readhillierdata.fit_energy_grid(1e8)[-1] >= 1e8
    assert readhillierdata.fit_energy_grid(20.9) is readhillierdata.fit_energy_div_threshold
    # the points up to 20.96 are the points of the default grid, so the default output does not change
    defaulttable = readhillierdata.get_seaton_phixstable(lambda_angstrom, sigmat, beta, s)
    assert defaulttable.shape == (1000, 2)
    assert np.array_equal(table[:1000], defaulttable)

    # the fit on a grid 40 times finer, with the same weights of the downsample
    ratio = np.linspace(1.0, grid_end, num=40 * len(table))
    direct = np.column_stack((ratio * threshold_ryd, sigmat * (beta + (1 - beta) / ratio) * ratio**-s))

    def reduce(tablein: np.ndarray, grid: np.ndarray = xgrid) -> np.ndarray:
        return reduce_phixs_tables_worker(6000.0, grid, tablein, interpolation=interpolation)

    assert reduce(table) == pytest.approx(reduce(direct), rel=1e-4)
    index = round((40.0 - 1.0) / phixsnuincrement)
    assert reduce(defaulttable)[index] == pytest.approx(0.525 * reduce(direct)[index], rel=0.01)

    # the default output grid ends below 20.96, and it gets the same numbers from the two tables
    defaultxgrid = output_xgrid(100, 0.1)
    assert np.array_equal(reduce(table, defaultxgrid), reduce(defaulttable, defaultxgrid))


def test_read_phixs_tables_gives_the_end_of_the_output_grid_to_the_fits():
    """read_phixs_tables() evaluates the fit of the K III ground level to the end of a wide output grid."""
    rhd.read_hyd_phixsdata()
    args = phixs_args(nphixspoints=401, phixsnuincrement=0.1)
    flog = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = rhd.read_levels_and_transitions(19, 3, flog)
        phixs = rhd.read_phixs_tables(19, 3, dflevels, args, flog)
    assert dflevels["levelname"][0].startswith("3p5_2Po")
    index = round((40.0 - 1.0) / 0.1)
    assert output_xgrid(401, 0.1)[index] == pytest.approx(40.0)
    # the file gives the term 3p5_2Po the fit sigma = 1.4382 Mb * (nu_edge / nu)^2
    assert phixs.crosssections[0][index] == pytest.approx(1.4382 / 40.0**2, rel=0.01)


def test_cmfgen_fit_functions():
    """Each analytic fit gives its formula's value at the threshold and at one point above it.

    The grid is 1 + 20 x^2 times the threshold for x from 0 to 1 in steps of 0.001. Index 500 is
    therefore 6 times the threshold.
    """
    lambda_angstrom = 911.753  # the H I edge
    threshold_ev = hc_in_ev_angstrom / lambda_angstrom
    threshold_ryd = threshold_ev / ryd_to_ev

    # type 1: sigma_t (beta + (1 - beta) / u) u^-s
    table = readhillierdata.get_seaton_phixstable(lambda_angstrom, 2.0, 0.5, 3.0)
    assert table.shape == (1000, 2)
    assert table[0, 0] == pytest.approx(threshold_ryd)
    assert table[0, 1] == 2.0
    u = table[500, 0] / threshold_ryd
    assert u == pytest.approx(6.0)
    assert table[500, 1] == pytest.approx(2.0 * (0.5 + 0.5 / u) * u**-3.0)

    # type 7: the same fit with the edge moved up by nu_o, so the cross section is zero below it.
    # nu_o = E_th / h puts the edge at twice the threshold energy.
    nu_o_1e15hz = threshold_ev / h_in_ev_seconds / 1e15
    table7 = readhillierdata.get_seaton_phixstable(lambda_angstrom, 2.0, 0.5, 3.0, nu_o=nu_o_1e15hz)
    assert table7[0, 1] == 0.0
    assert table7[200, 1] == 0.0  # u = 1.8
    # a step at the moved edge: a row of zero and a row of sigmat, both at u = 2. CMFGEN evaluates
    # the fit with a sharp test at the edge (sub_phot_gen.f: IF(RU .LE. 1.0D0)).
    stepindex = int(np.flatnonzero(table7[:, 0] >= 2.0 * threshold_ryd * (1 - 1e-12))[0])
    assert table7[stepindex : stepindex + 2, 0] == pytest.approx(2.0 * threshold_ryd)
    assert table7[stepindex : stepindex + 2, 1].tolist() == [0.0, 2.0]
    assert np.all(table7[:stepindex, 1] == 0.0)
    assert np.all(np.diff(table7[:, 0]) >= 0.0)
    # u = 2.8 is the ratio 1.4 to the moved edge, where the Seaton fit gives its value. The two
    # rows of the step come before this point.
    assert table7[302, 0] == pytest.approx(2.8 * threshold_ryd)
    assert table7[302, 1] == pytest.approx(2.0 * (0.5 + 0.5 / 1.4) * 1.4**-3.0)
    # an edge above the top of the grid (20.96 times the threshold) gives no step and no value
    table7_above = readhillierdata.get_seaton_phixstable(lambda_angstrom, 2.0, 0.5, 3.0, nu_o=25.0 * nu_o_1e15hz)
    assert table7_above.shape == (1000, 2)
    assert np.all(table7_above[:, 1] == 0.0)
    # an offset of zero puts the edge on the first grid point, where CMFGEN gives the fit: the type 1 table
    assert np.array_equal(readhillierdata.get_seaton_phixstable(lambda_angstrom, 2.0, 0.5, 3.0, nu_o=0.0), table)

    # type 5: 10^(a + b x + c x^2 + d x^3) with x = log10(min(u, e)), times (e / u)^2 above e
    table5 = readhillierdata.get_opproject_phixstable(lambda_angstrom, 1.0, 0.5, 0.0, 0.0, 3.0)
    assert table5[0, 1] == pytest.approx(10.0)
    x = np.log10(3.0)
    assert table5[500, 1] == pytest.approx(10 ** (1.0 + 0.5 * x) * (3.0 / 6.0) ** 2)

    # type 4: a polynomial in 1 / u, from the C IV 5s_2Se block of phot_data_A. At the threshold
    # it is the sum of the coefficients. A negative value of the polynomial becomes zero.
    coefficients = (-3.780e-3, 5.227e-2, 1.949, 1.223, -2.259, 1.122)
    table4 = readhillierdata.get_leibowitz_phixstable(lambda_angstrom, *coefficients)
    assert table4[0, 1] == pytest.approx(sum(coefficients))
    ru = 1 / 6.0
    expected4 = sum(coefficient * ru**power for power, coefficient in enumerate(coefficients))
    assert table4[500, 1] == pytest.approx(expected4)
    assert np.all(readhillierdata.get_leibowitz_phixstable(lambda_angstrom, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)[:, 1] == 0.0)
    assert readhillierdata.phixs_fit_functions[4] == (6, readhillierdata.get_leibowitz_phixstable)

    # type 6: a cubic in x = log10(u) below the break e, a straight line 10^(f + g x) above it
    table6 = readhillierdata.get_hummer_phixstable(lambda_angstrom, 1.0, -1.0, 0.0, 0.0, 0.5, 0.0, -2.0)
    assert table6[0, 1] == pytest.approx(10.0)
    assert table6[500, 1] == pytest.approx(6.0**-2.0)
    # a break above u = 6 tests the cubic at a point other than x = 0
    table6 = readhillierdata.get_hummer_phixstable(lambda_angstrom, 1.0, -1.0, 0.5, 0.25, 1.0, 0.0, -2.0)
    x6 = np.log10(6.0)
    assert table6[500, 1] == pytest.approx(10 ** (1.0 - x6 + 0.5 * x6**2 + 0.25 * x6**3))

    # type 9: the H I ground-state fit of Verner & Yakovlev (1995, A&AS, 109, 125-133, bibcode
    # 1995A&AS..109..125V) gives the 6.3 Mb threshold cross section
    fit = readhillierdata.VY95PhixsFitRow(
        n=1, l=0, E_th_eV=13.6, E_0=0.4298, sigma_0=5.475e4, y_a=32.88, P=2.963, y_w=0.0
    )
    table9 = readhillierdata.get_vy95_phixstable(lambda_angstrom, [fit])
    y = threshold_ev / 0.4298
    q = 5.5 - 0.5 * 2.963
    expected = 5.475e4 * (y - 1) ** 2 * y**-q * (1 + np.sqrt(y / 32.88)) ** -2.963
    assert table9[0, 1] == pytest.approx(expected)
    assert table9[0, 1] == pytest.approx(6.3, rel=0.02)


type9_lambda_angstrom = 1000.0
# the grid of get_vy95_phixstable() for that threshold, from the same product
type9_grid_ev = readhillierdata.fit_energy_div_threshold * (hc_in_ev_angstrom / type9_lambda_angstrom)


def type9_table_of_inner_shells(edge_ev: float, shell_count: int) -> np.ndarray:
    """Give the type 9 table of a level with inner shells at edge_ev. The first shell has a cross section of zero."""
    first = readhillierdata.VY95PhixsFitRow(1, 0, float(type9_grid_ev[0]), 1.0, 0.0, 1.0, 0.0, 1.0)
    inner = readhillierdata.VY95PhixsFitRow(2, 0, edge_ev, 1.0, 1.0, 1.0, 0.0, 1.0)
    return readhillierdata.get_vy95_phixstable(type9_lambda_angstrom, [first, *[inner] * shell_count])


def type9_inner_shell_sigma(energy_ev: np.ndarray) -> np.ndarray:
    """Give the cross section of one inner shell of type9_table_of_inner_shells() at or above its threshold."""
    return ((energy_ev - 1.0) ** 2 + 1.0) * energy_ev**-5.5


@pytest.mark.parametrize(
    ("edge_ev", "extra_rows"),
    [
        pytest.param(1.12345 * float(type9_grid_ev[0]), 2, id="between two samples"),
        pytest.param(float(type9_grid_ev[300]), 1, id="on a sample"),
        pytest.param(float(np.nextafter(type9_grid_ev[300], 0.0)), 2, id="next float below a sample"),
        pytest.param(float(np.nextafter(type9_grid_ev[300], np.inf)), 2, id="next float above a sample"),
    ],
)
@pytest.mark.parametrize("shell_count", [1, 2])
def test_type9_table_has_a_step_at_an_inner_shell_threshold(edge_ev, extra_rows, shell_count):
    """The table has two rows at the threshold of an inner shell: one without the shell and one with it.

    Shells with one threshold share the two rows. The downsample needs an energy column that does not decrease.
    """
    table = type9_table_of_inner_shells(edge_ev, shell_count)
    edge_ryd = edge_ev / ryd_to_ev
    assert len(table) == len(type9_grid_ev) + extra_rows
    assert np.all(np.diff(table[:, 0]) >= 0.0)
    first_open = int(np.argmax(table[:, 1] > 0.0))
    assert np.all(table[first_open:, 1] > 0.0)
    assert table[first_open - 1, 0] == table[first_open, 0] == edge_ryd
    assert table[first_open, 1] == pytest.approx(shell_count * float(type9_inner_shell_sigma(np.array(edge_ev))))


def test_type9_table_has_no_step_for_a_threshold_outside_the_grid():
    """A shell with its threshold at the threshold of the level is open in each row. One above the grid is closed."""
    table = type9_table_of_inner_shells(float(type9_grid_ev[0]), 1)
    assert len(table) == len(type9_grid_ev)
    assert table[0, 1] == pytest.approx(float(type9_inner_shell_sigma(type9_grid_ev[0])))
    assert np.all(table[:, 1] > 0.0)

    table = type9_table_of_inner_shells(1.5 * float(type9_grid_ev[-1]), 1)
    assert len(table) == len(type9_grid_ev)
    assert np.all(table[:, 1] == 0.0)


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_type9_downsample_matches_integrals_at_a_shell_step(interpolation):
    """Each output value at an inner-shell threshold agrees with the integral of the shell above the threshold.

    The integral has the weight of the output value: its interval in classic mode, and its basis function in
    linear mode.
    """
    threshold_ev = float(type9_grid_ev[0])
    edge_ev = 2.812345 * threshold_ev
    xgrid = output_xgrid(100, 0.03)
    table = type9_table_of_inner_shells(edge_ev, 1)
    actual = reduce_phixs_tables_worker(6000.0, xgrid, table, interpolation=interpolation)
    points = xgrid * threshold_ev
    pointid = 60
    assert points[pointid] < edge_ev < points[pointid + 1]
    kt_ev = 6000.0 * h_in_ev_seconds / h_over_kb_in_K_sec

    for index in (pointid,) if interpolation == "classic" else (pointid, pointid + 1):
        low = points[index] if interpolation == "classic" else points[index - 1]
        high = points[index + 1]
        energy = np.linspace(low, high, 400001)
        basis = np.ones_like(energy)
        if interpolation == "linear":
            basis = np.interp(energy, points[index - 1 : index + 2], [0.0, 1.0, 0.0])
        weight = energy**2 * np.exp(-(energy - low) / kt_ev) * basis
        sigma = np.where(energy >= edge_ev, type9_inner_shell_sigma(energy), 0.0)
        expected = np.trapezoid(sigma * weight, energy) / np.trapezoid(weight, energy)
        assert actual[index] == pytest.approx(expected, rel=2e-4)
    assert np.all(actual[:pointid] == 0.0)


def test_read_adf04_selects_the_nearest_temperature():
    """The collision strengths come from the tabulated temperature nearest to -electrontemperature.

    The Co III grid runs from 3150 K to 7590 K in steps of about 5 percent. 6000 K therefore
    selects the 6030 K column, and a low temperature selects the first column. A hard-coded string
    per element chose 5010 K before, whatever the command line said.
    """
    flog = io.StringIO()
    upsilons_6000 = upsilon_dict(readadasdata.read_adf04(adf04_sample_path(), flog, 6000.0, 27, 3)[2])
    assert "The collision strengths are the values at 6030 K." in flog.getvalue()

    flog = io.StringIO()
    upsilons_low = upsilon_dict(readadasdata.read_adf04(adf04_sample_path(), flog, 1000.0, 27, 3)[2])
    assert "The collision strengths are the values at 3150 K." in flog.getvalue()

    assert set(upsilons_6000) == set(upsilons_low)
    assert any(upsilons_6000[key] != upsilons_low[key] for key in upsilons_6000)

    assert readadasdata.adf04_number("5.01+03") == 5010.0
    assert readadasdata.adf04_number("1.00-02") == 0.01


def test_readhillierdata_warns_when_ground_lambda_disagrees_with_header(monkeypatch, tmp_path):
    """The ground level's Lam(A) must give the header's ionisation energy to four significant figures.

    The header value is the one adata.txt gets. A difference above that precision means the header
    and the level table disagree, which the log file must say. The test copies the H I file with
    its header value raised by one percent; the unchanged file gives no warning.
    """
    import contextlib

    ionfiles = readhillierdata.ions_data[1, 1]
    with xopen_check_extension(readhillierdata.hillier_osc_filename(1, 1)) as fosc:
        lines = fosc.readlines()
    for index, line in enumerate(lines):
        if line.rstrip().endswith("!Ionization energy"):
            value = line.split()[0]
            lines[index] = line.replace(value, f"{float(value) * 1.01:.4f}", 1)
            break
    else:
        pytest.fail("the H I oscillator file has no '!Ionization energy' line")
    (tmp_path / "hi_osc.dat").write_text("".join(lines))

    flog = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        ionization_energy_ev, _, _ = readhillierdata.read_levels_and_transitions(1, 1, flog)
    assert "WARNING: the ground level Lam(A)" not in flog.getvalue()

    # an absolute folder path replaces the ion folder in the joined path
    monkeypatch.setitem(
        readhillierdata.ions_data,
        (1, 1),
        ionfiles._replace(folder=str(tmp_path), levelstransitionsfilename="hi_osc.dat"),
    )
    flog = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        ionization_energy_raised_ev, _, _ = readhillierdata.read_levels_and_transitions(1, 1, flog)
    assert ionization_energy_raised_ev == pytest.approx(ionization_energy_ev * 1.01, rel=1e-5)
    assert "WARNING: the ground level Lam(A)" in flog.getvalue()


def test_readhillierdata_rejects_a_file_with_no_ionization_energy(monkeypatch, tmp_path):
    """A file with no '!Ionization energy' line fails with that message, not with a division by zero."""
    import contextlib

    ionfiles = readhillierdata.ions_data[1, 1]
    with xopen_check_extension(readhillierdata.hillier_osc_filename(1, 1)) as fosc:
        lines = [line for line in fosc.readlines() if not line.rstrip().endswith("!Ionization energy")]
    (tmp_path / "hi_osc.dat").write_text("".join(lines))
    monkeypatch.setitem(
        readhillierdata.ions_data,
        (1, 1),
        ionfiles._replace(folder=str(tmp_path), levelstransitionsfilename="hi_osc.dat"),
    )
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError, match="no '!Ionization energy' line"):
        readhillierdata.read_levels_and_transitions(1, 1, io.StringIO())


def test_clear_files_writes_no_phixsdata_with_nophixs(tmp_path):
    """--nophixs writes no cross sections, so clear_files() writes no phixsdata_v2.txt."""
    from artisatomic.output import clear_files

    phixspath = tmp_path / "phixsdata_v2.txt"
    (tmp_path / "adata.txt").write_text("an earlier run\n", encoding="utf-8")

    clear_files(phixs_args(nophixs=True, output_folder=str(tmp_path)))

    assert not phixspath.exists()
    # the other two files always start again, with their file comment only
    for filename in ("adata.txt", "transitiondata.txt"):
        lines = (tmp_path / filename).read_text(encoding="utf-8").splitlines()
        assert lines
        assert all(line.startswith("#") for line in lines)
        assert "an earlier run" not in lines
    transitioncomment = (tmp_path / "transitiondata.txt").read_text(encoding="utf-8")
    assert "temperature closest to 6000 K" in transitioncomment
    # each file comment explains each field of its file
    for field in ("Z", "ion_stage", "ntransitions", "lower, upper", "A", "coll_str", "forbidden"):
        assert f"\n# {field} " in transitioncomment, field
    adatacomment = (tmp_path / "adata.txt").read_text(encoding="utf-8")
    # each file comment says that its level numbers and ion stages start at 1 and not at 0
    for filecomment in (transitioncomment, adatacomment):
        assert "\n# NUMBERS START AT 1\n" in filecomment
        assert "start at 1, and not at 0" in filecomment
    for field in ("Z", "ion_stage", "nlevels", "ionisation_energy", "level_number", "energy", "g", "level_name"):
        assert f"\n# {field} " in adatacomment, field
    # a folder with no phixsdata_v2.txt is fine too
    clear_files(phixs_args(nophixs=True, output_folder=str(tmp_path)))
    assert not phixspath.exists()

    # a run that writes cross sections truncates the file and writes the header for the ions
    clear_files(phixs_args(nophixs=False, output_folder=str(tmp_path), optimaltemperature=5500))
    lines = phixspath.read_text(encoding="utf-8").splitlines()
    # ARTIS reads the first two numbers with no comment skip, so the file comment comes after them
    assert lines[:2] == ["100", " 3.0000000e-02"]
    assert len(lines) > 2
    assert all(line.startswith("#") for line in lines[2:])
    assert any("T=5500 K (option -optimaltemperature)" in line for line in lines)
    assert "# NUMBERS START AT 1" in lines
    assert any("Only the point number i of a table starts at 0" in line for line in lines)
    assert phixspath.read_text(encoding="utf-8").isascii()


@pytest.mark.parametrize(
    ("modulename", "pathname", "handler", "dataname", "strayname"),
    [
        ("readtanakajpltdata", "jpltpath", "tanakajplt", "26_1.txt.zst", "26_1 2.txt.zst"),
        ("readadasdata", "adaspath", "adas", "38_1.adf04.zst", "38_1 2.adf04.zst"),
    ],
)
def test_extend_ion_list_skips_a_file_name_that_names_no_ion(
    modulename, pathname, handler, dataname, strayname, tmp_path, monkeypatch, capsys
):
    """A stray file that the glob matches gives a warning, and the ion selection continues.

    A sync client leaves a conflict copy, e.g. "26_1 2.txt.zst", beside the data file. int() on
    the parts of that name stopped every run that used the built-in ion selection. The message
    named neither the reader nor the file.
    """
    module = importlib.import_module(f"artisatomic.{modulename}")
    (tmp_path / dataname).touch()
    (tmp_path / strayname).touch()
    monkeypatch.setattr(module, pathname, tmp_path)

    result = module.extend_ion_list([])

    atomic_number = int(dataname.split("_")[0])
    assert result == [(atomic_number, [(1, handler)])]
    assert strayname in capsys.readouterr().out


def test_read_adas_levels_and_transitions_sorts_the_level_ids(tmp_path, monkeypatch):
    """A collision row that gives the lower level first still gives a transition with the lower id first.

    read_adf04() sorts each collision pair, so a reversed transition pair matches no upsilon. The
    join in write_output_files() then misses, and write_transition_data() raises after adata.txt
    already holds the ion.
    """
    import contextlib

    adf04 = make_adf04(
        [
            "    1          4p65s2(1S)   (1)0( 0.0)            0.0000",
            "    2       4p65s15p1(3P)   (3)1( 0.0)        14317.5023",
        ],
        ["   1   2 1.00+08 5.00-01 5.00-01"],
        header="Xx+ 0        99         1     45932.2036(  )",
        temperatures=" 1.00    3       1.00+03 1.00+04",
    )
    (tmp_path / "99_1.adf04").write_text(adf04, encoding="utf-8")
    monkeypatch.setattr(readadasdata, "adaspath", tmp_path)

    with contextlib.redirect_stdout(io.StringIO()):
        _, _, adas_transitions, dfupsilon = readadasdata.read_adas_levels_and_transitions(
            99, 1, io.StringIO(), phixs_args()
        )

    # the ids are zero-based in memory, and both the transition and the upsilon name the same pair
    assert list(upsilon_dict(dfupsilon)) == [(0, 1)]
    assert adas_transitions.select("lowerlevel", "upperlevel").rows() == [(0, 1)]


def test_get_ion_handlers_builds_the_built_in_selection(tmp_path, monkeypatch):
    """A run with no ion handlers file selects ions that compositiondata.txt can hold.

    Every tests/*/ set supplies an ion handlers file, so no checksum set takes this branch. The
    test pins the properties of the selection and not the number of ions, which the available
    data sets decide.
    """
    import contextlib

    from artisatomic.base import check_ion_stages_contiguous
    from artisatomic.base import sort_ion_handlers
    from artisatomic.ionhandlers import get_ion_handlers

    if not Path(readhillierdata.hillier_ion_folder(26, 2)).is_dir():
        pytest.skip("the CMFGEN data set is not available here")
    # the built-in selection asks four readers, and the Floers+25 reader stops without its data
    if not readfloers25data.get_basepath(withforbidden=False).is_dir():
        pytest.skip("the Floers+25 test sample is not available here")

    # a directory with no artisatomicionhandlers.json, so the function builds the selection
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        ion_handlers = get_ion_handlers(1, 5, None)
        unlimited = get_ion_handlers(None, None, None)

    assert ion_handlers
    # compositiondata.txt gives the lowest and the highest ion stage of an element, and no list
    check_ion_stages_contiguous(ion_handlers)
    assert all(1 <= ion_stage <= 5 for _, listions in ion_handlers for ion_stage, _ in listions)
    assert ion_handlers == sort_ion_handlers(ion_handlers)

    # the limits remove ions. They never add one, and they never change the handler of an ion
    ions = {(atomic_number, ion) for atomic_number, listions in ion_handlers for ion in listions}
    ions_unlimited = {(atomic_number, ion) for atomic_number, listions in unlimited for ion in listions}
    assert ions <= ions_unlimited

    # the ADAS Sr I file gives collision strengths, so the ADAS reader comes before the Kurucz ions
    handler_of_ion = {
        (atomic_number, ion_stage): handler for atomic_number, listions in unlimited for ion_stage, handler in listions
    }
    assert handler_of_ion[38, 1] == "adas"
    assert handler_of_ion[38, 2] == "kurucz"


def test_log_comment_records_for_an_ionlog_only():
    """A plain stream gets the log line and records nothing, so the older callers stay valid."""
    from artisatomic.base import IonLog
    from artisatomic.base import log_comment

    stream = io.StringIO()
    flog = IonLog(stream)
    log_comment(flog, ("adata", "phixsdata"), "Reading a file")
    assert stream.getvalue() == "Reading a file\n"
    assert flog.comments == {"adata": ["Reading a file"], "transitiondata": [], "phixsdata": ["Reading a file"]}

    # a second IonLog with the same dictionary adds to the same lists, as the write pass does
    log_comment(IonLog(io.StringIO(), flog.comments), ("adata",), "second pass")
    assert flog.comments["adata"] == ["Reading a file", "second pass"]

    plainstream = io.StringIO()
    log_comment(plainstream, ("adata",), "Reading a file")
    assert plainstream.getvalue() == "Reading a file\n"


def test_log_source_labels_the_log_line_and_records_a_plain_source_line():
    """Each pass logs its own source, so the log says what the source is for. The block needs "source:"."""
    from artisatomic.base import IonLog
    from artisatomic.base import log_source

    stream = io.StringIO()
    flog = IonLog(stream)
    log_source(flog, ("phixsdata",), "the cross sections", "a data set")
    assert stream.getvalue() == "source of the cross sections: a data set\n"
    assert flog.comments == {"adata": [], "transitiondata": [], "phixsdata": ["source: a data set"]}

    plainstream = io.StringIO()
    log_source(plainstream, ("adata",), "the levels", "a data set")
    assert plainstream.getvalue() == "source of the levels: a data set\n"


def test_read_adf04_logs_the_file_before_its_origin(tmp_path):
    """The block names the file first, and then the sentence about who made it."""
    from artisatomic import readadasdata
    from artisatomic.base import IonLog

    filepath = write_hydrogen_adf04(tmp_path, ["   2   1 1.00+08 5.00-01 5.00-01"])
    flog = IonLog(io.StringIO())
    readadasdata.read_adf04(
        filepath, flog, 5000.0, 1, 1, contents="The levels and the collision strengths", origin="A group made the file."
    )
    lines = flog.comments["adata"]
    assert lines[0].startswith("The levels and the collision strengths come from ")
    assert lines[0].endswith("/1_1.adf04.")
    assert lines[1] == "A group made the file."
    assert flog.comments["transitiondata"][:2] == lines[:2]


def test_write_comment_block_gives_every_part_of_a_line_a_hash():
    """ARTIS reads a line with no # as data, so a line break in a log line must not end the comment."""
    from artisatomic.base import IonLog
    from artisatomic.output import write_comment_block

    flog = IonLog(io.StringIO())
    flog.comments["transitiondata"].extend(["Temperatures:\n0.1, 0.2", "source: a data set"])
    out = io.StringIO()
    write_comment_block(out, "transitiondata", ("Z=26 Fe II",), flog)
    # the source line comes directly after the title lines, wherever a reader recorded it
    assert out.getvalue() == "# Z=26 Fe II\n# source: a data set\n# Temperatures:\n# 0.1, 0.2\n"

    # no title line and a plain stream: the writer tests that pin the whole output depend on this
    out = io.StringIO()
    write_comment_block(out, "transitiondata", (), io.StringIO())
    assert not out.getvalue()


def test_write_comment_block_needs_exactly_one_source_line():
    """A block with no source line means that a reader does not state its source, so the run must stop."""
    from artisatomic.base import IonLog
    from artisatomic.output import write_comment_block

    flog = IonLog(io.StringIO())
    flog.comments["phixsdata"].append("Reading a file")
    with pytest.raises(ValueError, match="needs one source line but has 0"):
        write_comment_block(io.StringIO(), "phixsdata", ("Z=26 Fe II", "handler: cmfgen"), flog)

    flog.comments["phixsdata"] += ["source: a data set", "source: a second data set"]
    with pytest.raises(ValueError, match="needs one source line but has 2"):
        write_comment_block(io.StringIO(), "phixsdata", ("Z=26 Fe II", "handler: cmfgen"), flog)


def artis_noncommentline(lines: list[str], pos: int) -> int:
    """Return the index of the next line that get_noncommentline() of ARTIS (input.h) returns."""
    while not lines[pos].strip() or lines[pos].lstrip().startswith("#"):
        pos += 1
    return pos


def two_level_iondata(ion_stage: int, nphixspoints: int, *, has_phixs: bool, is_top_ion: bool = False):
    """Build an ion with two levels and one collision strength, with or without cross section tables."""
    import dataclasses

    from artisatomic.base import empty_comments

    comments = empty_comments()
    # the source line is not the first line here, and the writer must put it first
    comments["adata"] += ["Reading osc_data", "source: the source of the levels"]
    comments["transitiondata"] += ["source: the source of the levels", "Temperatures:\n0.1, 0.2"]
    comments["phixsdata"] += ["source: the source of the cross sections"]
    return dataclasses.replace(
        make_iondata(ion_stage, is_top_ion=is_top_ion),
        dfenergylevels=pl.DataFrame(
            {
                "levelid": [0, 1],
                "energyabovegsinpercm": [0.0, 1000.0],
                "g": [9.0, 7.0],
                "parity": [0, 1],
                "levelname": [f"gs{ion_stage}", f"excited{ion_stage} # not a comment"],
            }
        ),
        dfupsilon=upsilon_frame({(0, 1): 0.5}),
        photoionization_crosssections=np.ones((2, nphixspoints)) if has_phixs else np.empty((0, nphixspoints)),
        # one target for level id 0 and two targets for level id 1, so both table forms occur
        photoionization_targetfractions=[[(0, 1.0)], [(0, 0.25), (1, 0.75)]] if has_phixs else [],
        photoionization_thresholds_ev=np.array([10.0, 9.0]) if has_phixs else np.empty(0),
        comments=comments,
    )


def test_output_files_with_comment_blocks_follow_the_artis_read_rules(tmp_path):
    """Read the output files as ARTIS does (input.cc), so a comment at a wrong position fails here.

    ARTIS skips a comment line only before the header of an ion or of a cross section table.
    Inside a block it takes a fixed count of lines, whatever they hold.
    """
    from artisatomic.output import clear_files
    from artisatomic.output import write_output_files

    nphixspoints = 3
    tmpargs = phixs_args(output_folder=str(tmp_path), nphixspoints=nphixspoints, phixsnuincrement=0.1)

    # Fe II has no cross section table, and it is not the top ion
    ionstages = [1, 2, 3, 4]
    iondatalist = [
        two_level_iondata(ion_stage, nphixspoints, has_phixs=ion_stage in {1, 3}, is_top_ion=ion_stage == 4)
        for ion_stage in ionstages
    ]
    clear_files(tmpargs)
    write_output_files(26, iondatalist, tmpargs)

    # all ions share one log file, and each pass names its ion
    logtext = (tmp_path / "artisatomiclog.txt").read_text(encoding="utf-8")
    for ionstr in ("Fe I", "Fe II", "Fe III", "Fe IV"):
        assert logtext.count(f"Z=26 {ionstr} output:") == 1

    adatatext = (tmp_path / "adata.txt").read_text(encoding="utf-8")
    assert "# Z=26 Fe II\n# handler: cmfgen\n# source: the source of the levels\n# Reading osc_data\n" in adatatext
    lines = adatatext.splitlines()
    pos = 0
    for ion_stage in ionstages:
        pos = artis_noncommentline(lines, pos)
        atomic_number, ion_stage_in, nlevels, _ionpot = lines[pos].split()
        assert (int(atomic_number), int(ion_stage_in), int(nlevels)) == (26, ion_stage, 2)
        for levelnumber, levelline in enumerate(lines[pos + 1 : pos + 1 + 2], start=1):
            levelnumber_in, energy, g, ntransitions = levelline.split()[:4]
            assert (int(levelnumber_in), float(g), int(ntransitions)) == (levelnumber, [9.0, 7.0][levelnumber - 1], 1)
            assert float(energy) >= 0.0
        pos += 1 + 2

    transitiontext = (tmp_path / "transitiondata.txt").read_text(encoding="utf-8")
    assert "# Temperatures:\n# 0.1, 0.2\n" in transitiontext
    assert "# source: the source of the levels\n" in transitiontext
    lines = transitiontext.splitlines()
    pos = 0
    for ion_stage in ionstages:
        pos = artis_noncommentline(lines, pos)
        assert [int(field) for field in lines[pos].split()] == [26, ion_stage, 1]
        # ARTIS counts the columns of the first row, so the row must hold five numbers and no more
        assert [float(field) for field in lines[pos + 1].split()] == [1.0, 2.0, 0.0, 0.5, 0.0]
        pos += 1 + 1

    phixstext = (tmp_path / "phixsdata_v2.txt").read_text(encoding="utf-8")
    # one block for each ion with a table, and not one for each of the two tables of an ion
    assert phixstext.count("# source: the source of the cross sections\n") == 2
    assert [line for line in phixstext.splitlines() if line.startswith("# Z=")] == ["# Z=26 Fe I", "# Z=26 Fe III"]
    # an ion with no table gets no block, because a block must come directly before a table header
    assert "# Z=26 Fe II\n" not in phixstext
    assert not phixstext.splitlines()[-1].startswith("#")
    # the file holds the two grid numbers and the tables of each ion already
    assert "Downsample" not in phixstext
    lines = phixstext.splitlines()
    # ARTIS reads the first two numbers with no comment skip
    assert int(lines[0]) == nphixspoints
    assert float(lines[1]) == 0.1
    pos = 2
    tables = []
    while any(line.strip() and not line.lstrip().startswith("#") for line in lines[pos:]):
        pos = artis_noncommentline(lines, pos)
        _, upperionstage, targetlevel, lowerionstage, lowerlevel, _threshold = lines[pos].split()
        assert int(upperionstage) == int(lowerionstage) + 1
        pos += 1
        if int(targetlevel) == -1:
            pos = artis_noncommentline(lines, pos)
            ntargets = int(lines[pos])
            pos += 1
            for _ in range(ntargets):
                pos = artis_noncommentline(lines, pos)
                assert len(lines[pos].split()) == 2
                pos += 1
        # ARTIS reads the points with >>, which stops at a #
        assert [float(line) for line in lines[pos : pos + nphixspoints]] == [1.0] * nphixspoints
        pos += nphixspoints
        tables.append((int(lowerionstage), int(lowerlevel)))
    assert tables == [(1, 1), (1, 2), (3, 1), (3, 2)]


def test_write_comment_block_writes_ascii_only():
    """A program that opens an output file with the encoding of an ASCII locale must not stop on an author name."""
    from artisatomic.base import IonLog
    from artisatomic.output import write_comment_block

    flog = IonLog(io.StringIO())
    flog.comments["adata"].append("source: Flörs, A., Martínez-Pinedo, G., Kitovienė, L.")
    out = io.StringIO()
    write_comment_block(out, "adata", (), flog)
    assert out.getvalue() == "# source: Flors, A., Martinez-Pinedo, G., Kitoviene, L.\n"
    assert out.getvalue().isascii()


def test_ionlog_drops_the_comments_of_a_read_that_runs_again():
    """The CMFGEN reader reads a file a second time after a rewrite as utf-8, and no comment line must occur twice."""
    from artisatomic.base import IonLog
    from artisatomic.base import log_comment

    flog = IonLog(io.StringIO())
    log_comment(flog, ("adata",), "source: a data set")
    counts = flog.comment_counts()
    log_comment(flog, ("adata", "transitiondata"), "Reading osc_data")
    flog.drop_comments_after(counts)
    log_comment(flog, ("adata", "transitiondata"), "Reading osc_data")
    assert flog.comments == {
        "adata": ["source: a data set", "Reading osc_data"],
        "transitiondata": ["Reading osc_data"],
        "phixsdata": [],
    }


def test_cmfgen_reader_records_each_comment_one_time_after_the_utf8_retry(monkeypatch):
    """The run that rewrites a file as utf-8 must give the same comment block as each later run."""
    from artisatomic.base import IonLog
    from artisatomic.base import log_comment

    attempts = []

    def fake_read(_atomic_number, _ion_stage, flog):
        log_comment(flog, ("adata", "transitiondata"), "Reading osc_data")
        attempts.append(1)
        if len(attempts) == 1:
            encoding = "utf-8"
            raise UnicodeDecodeError(encoding, b"\xed", 0, 1, "invalid continuation byte")
        return 1.0, pl.DataFrame(), pl.DataFrame()

    monkeypatch.setattr(readhillierdata, "read_levels_and_transitions_from_file", fake_read)
    monkeypatch.setattr(readhillierdata, "rewrite_file_as_utf8", lambda _filename: True)

    flog = IonLog(io.StringIO())
    readhillierdata.read_levels_and_transitions(26, 2, flog)
    assert len(attempts) == 2
    assert flog.comments["adata"] == ["Reading osc_data"]
    assert flog.comments["transitiondata"] == ["Reading osc_data"]


def test_each_reader_of_the_registry_takes_a_log():
    """read_ion_data() gives each reader (atomic_number, ion_stage, flog), so each one must take a third argument."""
    import inspect

    from artisatomic.iondata import handlers

    for name, handler in handlers.items():
        parameters = list(inspect.signature(handler.read_levels_and_transitions).parameters)
        assert parameters[:3] == ["atomic_number", "ion_stage", "flog"], name
        assert handler.description, name


def test_hydrogenic_estimate_records_its_source_only_with_a_table():
    """An ion that got no hydrogenic table must not name the estimate as the source of its cross sections."""
    from artisatomic.base import IonLog

    levels = pl.DataFrame({"levelid": [0], "energyabovegsinpercm": [0.0], "g": [2.0], "levelname": ["3s_2Se"]})
    args = phixs_args()

    flog = IonLog(io.StringIO())
    crosssections, _, _ = match_hydrogenic_phixs(11, levels, 5.139, "mons", None, args, flog)
    assert len(crosssections) == 0
    assert flog.comments["phixsdata"] == []

    flog = IonLog(io.StringIO())
    crosssections, _, _ = match_hydrogenic_phixs(
        11, levels, 5.139, "cmfgen", readhillierdata.get_level_valence_n, args, flog
    )
    assert len(crosssections) == 1
    assert len(flog.comments["phixsdata"]) == 1
    sourceline = flog.comments["phixsdata"][0]
    assert sourceline.startswith("source: the hydrogenic estimate of artisatomic")
    assert "gbf_n_data.dat" in sourceline
    assert sourceline.endswith("atomic-data-hillier/atomic_21jun23/HYD/I/5dec96/gbf_n_data.dat")


def run_main_with_no_ion_read(monkeypatch, outputfolder) -> None:
    """Run cli.main() with no read of an ion. The read needs the data sets, and the callers test the files of the run only."""
    from artisatomic import cli

    monkeypatch.setattr(cli, "process_files", lambda _ion_handlers, _args: None)
    # main() moves the files of atomic-data-qub of the repository, which a test must not do
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    # the run reads no ion, so the test needs no CMFGEN data set
    monkeypatch.setattr(readhillierdata, "check_data_folder", lambda: None)
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-output_folder", str(outputfolder)])
    cli.main()


def test_main_writes_one_log_file_and_the_handlers_record_beside_the_output_files(tmp_path, monkeypatch):
    """The log of all ions is artisatomiclog.txt, and it sits with the record of the ion handlers beside adata.txt."""
    handlers = [[38, [[1, "kurucz"], [2, "kurucz"]]]]
    (tmp_path / "artisatomicionhandlers.json").write_text(json.dumps(handlers), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    # a log of an earlier run must not stay in the file
    (outputfolder / "artisatomiclog.txt").write_text("the log of an earlier run\n", encoding="utf-8")
    run_main_with_no_ion_read(monkeypatch, outputfolder)

    assert {path.name for path in outputfolder.iterdir()} == {
        "adata.txt",
        "compositiondata.txt",
        "transitiondata.txt",
        "phixsdata_v2.txt",
        "artisatomiclog.txt",
        "artisatomicionhandlers_used.json",
    }
    assert json.loads((outputfolder / "artisatomicionhandlers_used.json").read_text(encoding="utf-8")) == handlers
    assert not (outputfolder / "artisatomiclog.txt").read_text(encoding="utf-8")


def test_main_into_the_working_directory_leaves_the_input_file_of_the_ion_handlers_alone(tmp_path, monkeypatch):
    """get_ion_handlers() reads ./artisatomicionhandlers.json, so the record of a run must not get that name."""
    from artisatomic import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "get_builtin_ion_handlers", lambda **_limits: [(38, [(1, "kurucz"), (2, "kurucz")])])
    run_main_with_no_ion_read(monkeypatch, ".")

    assert not (tmp_path / "artisatomicionhandlers.json").exists()
    record = json.loads((tmp_path / "artisatomicionhandlers_used.json").read_text(encoding="utf-8"))
    assert record == [[38, [[1, "kurucz"], [2, "kurucz"]]]]


def test_main_removes_the_log_folder_of_an_earlier_release(tmp_path, capsys):
    """The per-ion logs of an earlier release must not stay beside the log file of a new run."""
    from artisatomic.cli import remove_old_log_folder

    oldfolder = tmp_path / "atomic_data_logs"
    oldfolder.mkdir()
    (oldfolder / "fe2.txt").write_text("an old log\n", encoding="utf-8")
    (oldfolder / "artisatomicionhandlers.json").write_text("[]", encoding="utf-8")
    remove_old_log_folder(tmp_path)
    assert not oldfolder.exists()
    assert "stays" not in capsys.readouterr().out

    # a file that the earlier release did not write stays, and so does its folder. The earlier
    # release gave a log the element symbol and the ion stage as its name.
    oldfolder.mkdir()
    # he4.txt and n9.txt name an ion stage that the element does not have. n1.txt is the log of N I.
    usernames = ["fe.txt", "fe02.txt", "he4.txt", "n9.txt", "notes.md", "notes.txt", "xx2.txt"]
    for name in ("fe2.txt", "he3.txt", "n1.txt", "n8.txt", "u12.txt", *usernames):
        (oldfolder / name).write_text("text\n", encoding="utf-8")
    remove_old_log_folder(tmp_path)
    assert sorted(path.name for path in oldfolder.iterdir()) == usernames
    # the run says why the folder stays, because the folder can still hold a log of an earlier release
    assert (
        f"{oldfolder} stays, because it holds files that are not logs of an earlier release, for example fe.txt."
        in capsys.readouterr().out
    )

    # no folder is fine too
    remove_old_log_folder(tmp_path / "artis_files")
    assert not (tmp_path / "artis_files").exists()

    # a symbolic link to a folder stays, and its target keeps each file. The target can be a
    # folder that the user also uses for other files.
    target = tmp_path / "logs_on_another_disk"
    target.mkdir()
    (target / "fe2.txt").write_text("an old log\n", encoding="utf-8")
    linkfolder = tmp_path / "linked"
    linkfolder.mkdir()
    (linkfolder / "atomic_data_logs").symlink_to(target)
    remove_old_log_folder(linkfolder)
    assert (linkfolder / "atomic_data_logs").is_symlink()
    assert [path.name for path in target.iterdir()] == ["fe2.txt"]
    assert "is a symbolic link, so the run removes no log of an earlier release from it." in capsys.readouterr().out


def test_description_of_ion_names_the_source_of_a_special_ion():
    """U II and U III of the FAC handler, and Co IV of the ADAS handler, do not come from the shared source."""
    from artisatomic import readadasdata
    from artisatomic import readfacdata
    from artisatomic.iondata import handlers

    assert handlers["fac"].description is readfacdata.description_of_ion
    assert readfacdata.description_of_ion(60, 2) == readfacdata.description
    assert readfacdata.description_of_ion(92, 2) == readfacdata.description_uranium
    assert readfacdata.description_of_ion(92, 3) == readfacdata.description_uranium
    assert readfacdata.description_of_ion(92, 4) == readfacdata.description
    assert "Paper_Nd_U" in readfacdata.description_uranium

    assert handlers["adas"].description is readadasdata.description_of_ion
    assert readadasdata.description_of_ion(27, 3) == readadasdata.description
    assert readadasdata.description_of_ion(27, 4) == readadasdata.description_co4
    assert "adf04" not in readadasdata.description_co4


def test_file_comment_gives_the_creation_time_in_utc(tmp_path, monkeypatch):
    """Each output file names its creation time, and the time of a checksum run is the same for each run."""
    from artisatomic import base
    from artisatomic.output import clear_files

    # CI sets the test mode for all tests, and the test mode comes before SOURCE_DATE_EPOCH
    monkeypatch.setattr(base, "TESTMODE", False)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1790000000")
    clear_files(phixs_args(output_folder=str(tmp_path)))
    for filename in ("adata.txt", "transitiondata.txt", "phixsdata_v2.txt"):
        assert "wrote this file at 2026-09-21T14:13:20Z (UTC)." in (tmp_path / filename).read_text(encoding="utf-8")

    for badvalue in ("", "abc", "1e9", "-1", "99999999999999999999"):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", badvalue)
        with pytest.raises(ValueError, match="SOURCE_DATE_EPOCH must be a count of seconds"):
            base.creation_time_utc()

    # The test mode gives a time of zero, so the checksum recipe needs no other variable. A build
    # environment can set SOURCE_DATE_EPOCH for its own use, and that must not change the checksums.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1790000000")
    monkeypatch.setattr(base, "TESTMODE", True)
    assert base.creation_time_utc() == "1970-01-01T00:00:00Z"

    # a normal run gives the time of the run
    monkeypatch.setattr(base, "TESTMODE", False)
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    assert re.fullmatch(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", base.creation_time_utc())


def test_to_ascii_keeps_a_dash_and_the_letter_of_an_accent():
    """A character with no ASCII form must not go away, because the text on its two sides would then join."""
    from artisatomic.base import comment_lines
    from artisatomic.base import to_ascii

    # chr() and not the characters, because ruff rejects a string with a character that looks like an ASCII one
    endash, minussign, timessign, greaterequal, alpha, lineseparator = (
        chr(0x2013),
        chr(0x2212),
        chr(0x00D7),
        chr(0x2265),
        chr(0x03B1),
        chr(0x2028),
    )
    # the JPLT files of Pr II and Tb II name these two ranges of elements, with an en dash and a minus sign
    assert to_ascii(f"Elements. I. Pr{endash}Gd") == "Elements. I. Pr-Gd"
    assert to_ascii(f"Elements. II. Tb{minussign}Yb") == "Elements. II. Tb-Yb"
    assert to_ascii("Flörs, Martínez-Pinedo, Kitovienė") == "Flors, Martinez-Pinedo, Kitoviene"
    assert to_ascii(f"1{timessign}10 and {greaterequal}5 and {alpha}") == "1x10 and >=5 and ?"
    for text in (f"Pr{endash}Gd", f"a{lineseparator}b", alpha, ""):
        for commentline in comment_lines([text]):
            assert commentline.startswith("#")
            assert commentline.endswith("\n")
            assert commentline.count("\n") == 1
            assert commentline.isascii()


def test_path_in_data_folder_starts_with_the_repository_name_of_the_folder(tmp_path):
    """A data folder can be a symbolic link, and the name of the link target must not go into an output file."""
    from artisatomic.base import path_in_data_folder

    target = tmp_path / "bulk_disk" / "kurucz_2024"
    (target / "zztar").mkdir(parents=True)
    datafolder = tmp_path / "repository" / "atomic-data-kurucz"
    datafolder.parent.mkdir()
    datafolder.symlink_to(target, target_is_directory=True)

    # a reader has the path of the file after resolve(), so it holds the name of the link target
    resolvedfile = (datafolder / "zztar" / "gf3800.all").resolve()
    assert "kurucz_2024" in str(resolvedfile)
    assert path_in_data_folder(resolvedfile, datafolder) == "atomic-data-kurucz/zztar/gf3800.all"

    # a reader takes a plain file or a compressed file, and the output must be the same for the two
    compressedfile = (datafolder / "zztar" / "gf3800.all.zst").resolve()
    assert path_in_data_folder(compressedfile, datafolder) == "atomic-data-kurucz/zztar/gf3800.all"

    # a file that is not in the data folder keeps its own path, with no folder name before it
    otherfile = tmp_path / "repository" / "other.txt"
    assert path_in_data_folder(otherfile, datafolder) == str(otherfile)


def test_ion_label():
    """The comment blocks and the log file name an ion in the same way."""
    from artisatomic.base import ion_label

    assert ion_label(26, 2) == "Z=26 Fe II"


def test_resolve_pass_records_a_target_that_matches_no_level(tmp_path):
    """The fallback to the ground state sets the upper level of the tables, so the comment block must show it."""
    from artisatomic.iondata import resolve_photoion_targetfractions

    lower = make_iondata(1, is_top_ion=False, targetconfigs=[[("no such level", 1.0)]])
    logpath = tmp_path / "artisatomiclog.txt"
    resolve_photoion_targetfractions([lower, make_iondata(2, is_top_ion=True)], 26, logpath)

    assert lower.photoionization_targetfractions == [[(0, 1.0)]]
    warning = "WARNING: photoionisation target 'no such level' matched no level of the upper ion"
    assert [line for line in lower.comments["phixsdata"] if line.startswith(warning)]
    logtext = logpath.read_text(encoding="utf-8")
    assert "Z=26 Fe I photoionisation targets:" in logtext
    assert warning in logtext

    # an ion with no target names has nothing to resolve, so the log file gets no empty section
    logpath.write_text("", encoding="utf-8")
    resolve_photoion_targetfractions([make_iondata(1, is_top_ion=False), make_iondata(2, is_top_ion=True)], 26, logpath)
    assert not logpath.read_text(encoding="utf-8")


def test_hydrogenic_estimate_gives_one_summary_of_the_levels_with_no_table():
    """The log file gets a warning for each such level, and the comment block gets one count line."""
    from artisatomic.base import IonLog

    levels = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "energyabovegsinpercm": [0.0, 1000.0, 1.0e6],
            "g": [2.0, 2.0, 2.0],
            "levelname": ["3s_2Se", "a name with no quantum number", "9s_2Se"],
        }
    )
    flog = IonLog(io.StringIO())
    match_hydrogenic_phixs(11, levels, 5.139, "cmfgen", readhillierdata.get_level_valence_n, phixs_args(), flog)
    summaries = [line for line in flog.comments["phixsdata"] if "got no hydrogenic table" in line]
    expected = (
        "2 of the lowest 3 levels got no hydrogenic table: 1 are at or above the ionisation energy, 1 have a level"
        " name with no principal quantum number, and 0 have an n outside the hydrogenic tables."
    )
    assert summaries == [expected]


def test_phot_file_reader_rejects_a_target_that_a_second_file_or_line_repeats(tmp_path):
    """Each phot file of an ion has one target, and two files of an ion must not name the same target.

    combine_phixs_routes() takes each file as one route to its target. Two routes to one target,
    or a file with two targets, would give cross sections to the wrong target with no message.
    """
    from artisatomic.readhillierdata import PhotFileReader

    def phot_text(targetlines: str) -> str:
        return (
            "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
            "1                                       !Number of energy levels\n"
            "2.0D0                                   !Screened nuclear charge\n"
            f"{targetlines}"
            "Megabarns                               !Cross-section unit\n"
            "False                                   !Split J levels\n"
            "A                                       !Configuration name\n"
            "20                                      !Type of cross-section\n"
            "2                                       !Number of cross-section points\n"
            "1.0 4.0\n2.0 1.0\n\n"
        )

    onetarget = "5s2_5p6_1Se                             !Final state in ion\n"
    othertarget = "5s2_5p5_2Po                             !Final state in ion\n"
    for name, targetlines in (("phot_A", onetarget), ("phot_B", onetarget), ("phot_C", onetarget + othertarget)):
        (tmp_path / name).write_text(phot_text(targetlines), encoding="utf-8")

    # the second file of the ion names the target of the first file
    reader = PhotFileReader(56, 2, 2, [911.0], {"A": 0}, {"A": 0}, io.StringIO())
    reader.read_file(0, tmp_path / "phot_A", "phot_A")
    assert reader.phixstargets == ["5s2_5p6_1Se", ""]
    with pytest.raises(ValueError, match="Multiple phixs files for the same target configuration 5s2_5p6_1Se"):
        reader.read_file(1, tmp_path / "phot_B", "phot_B")

    # one file with two target lines
    reader = PhotFileReader(56, 2, 1, [911.0], {"A": 0}, {"A": 0}, io.StringIO())
    with pytest.raises(ValueError, match="phot_C has more than one '!Final state in ion' line"):
        reader.read_file(0, tmp_path / "phot_C", "phot_C")


def test_log_detail_gives_one_count_line_for_each_kind():
    """The log file gets each detail line, and the comment block gets the first line of a kind with its count."""
    from artisatomic.base import IonLog
    from artisatomic.base import log_comment
    from artisatomic.base import log_detail

    stream = io.StringIO()
    flog = IonLog(stream)
    log_comment(flog, ("transitiondata",), "source: a data set")
    for upper in ("B", "C", "D"):
        log_detail(
            flog, ("transitiondata",), "swapped transition levels", f"WARNING: Swapped transition levels A -> {upper}"
        )
    log_detail(flog, ("transitiondata",), "discarded upsilon", "Discarded upsilon=0.500 for A -> B")
    log_comment(flog, ("transitiondata",), "Read 4 effective collision strengths")

    assert stream.getvalue().count("Swapped transition levels") == 3
    assert flog.comments["transitiondata"] == [
        "source: a data set",
        "WARNING: Swapped transition levels A -> B (the first of 3 such lines in the log file)",
        # one line of a kind goes into the block as it is
        "Discarded upsilon=0.500 for A -> B",
        "Read 4 effective collision strengths",
    ]

    # a read that runs again starts each count again, so no count line shows the lines of two reads
    flog = IonLog(io.StringIO())
    counts = flog.comment_counts()
    log_detail(flog, ("adata",), "level name with no LS term", "The Hillier level name 'x' has no LS term")
    log_detail(flog, ("adata",), "level name with no LS term", "The Hillier level name 'y' has no LS term")
    flog.drop_comments_after(counts)
    log_detail(flog, ("adata",), "level name with no LS term", "The Hillier level name 'x' has no LS term")
    assert flog.comments["adata"] == ["The Hillier level name 'x' has no LS term"]

    # a plain stream records nothing
    plainstream = io.StringIO()
    log_detail(plainstream, ("adata",), "kind", "a detail line")
    assert plainstream.getvalue() == "a detail line\n"


def kurucz_whole_lines(rows: list[tuple[float, float, str, float, float, str, float]]) -> pl.DataFrame:
    """Make gfall rows of whole lines from (lower energy, lower J, lower label, upper energy, upper J, upper label, loggf)."""
    columns = [
        "energyabovegsinpercm_lower",
        "j_lower",
        "label_lower",
        "energyabovegsinpercm_upper",
        "j_upper",
        "label_upper",
        "loggf",
    ]
    return pl.DataFrame(rows, schema=columns, orient="row").with_columns(
        isotope=pl.lit(0), log_f_hyperfine=pl.lit(0.0), log_iso_abundance=pl.lit(0.0)
    )


def test_assign_missing_j_gives_one_j_or_divides_the_line():
    """A J = 0.0 level takes the one J that the line permits, or the reader divides the line between the J levels."""
    from artisatomic.base import IonLog

    # Sr II: the file gives 4f 2F J = 5/2 and 7/2 at one energy, and J = 0.0 on the lines from 4f to nd
    dfgfall = kurucz_whole_lines(
        [
            (14555.9, 1.5, "4d 2D", 60991.7, 2.5, "4f 2F", 0.318),
            (14836.24, 2.5, "4d 2D", 60991.7, 3.5, "4f 2F", 0.398),
            (60991.7, 0.0, "4f 2F", 78702.4, 2.5, "8d 2D", -2.848),
            (60991.7, 0.0, "4f 2F", 78702.4, 2.5, "8d 2D", -1.547),
            (60991.7, 0.0, "4f 2F", 78688.8, 1.5, "8d 2D", -1.618),
        ]
    )
    flog = IonLog(io.StringIO())
    assigned = readkuruczdata.assign_missing_j(dfgfall, 37, flog)
    assert assigned.columns == dfgfall.columns
    # only 2F5/2 can go to 2D3/2. Both 2F5/2 and 2F7/2 can go to 2D5/2, so each of those lines is divided.
    assert assigned["j_lower"].to_list() == [1.5, 2.5, 2.5, 3.5, 2.5, 3.5, 2.5]
    gf = 10 ** assigned["loggf"]
    assert gf[2:4].to_list() == pytest.approx([10**-2.848 * 6 / 14, 10**-2.848 * 8 / 14])
    assert gf.sum() == pytest.approx((10 ** dfgfall["loggf"]).sum())
    assert any(line.startswith("On 1 line, ") for line in flog.comments["transitiondata"])
    assert any(line.startswith("On 2 lines, ") for line in flog.comments["transitiondata"])

    # In II: the upper level s6p 1P has J = 0.0 on a line from s6s 3S J = 1, and 1P has only J = 1
    dfgfall = kurucz_whole_lines(
        [
            (0.0, 0.0, "5s2 1S", 109775.39, 1.0, "s6p 1P", -1.777),
            (93919.03, 1.0, "s6s 3S", 109775.39, 0.0, "s6p 1P", -1.186),
        ]
    )
    assigned = readkuruczdata.assign_missing_j(dfgfall, 48, io.StringIO())
    assert assigned["j_upper"].to_list() == [1.0, 1.0]
    assert assigned["loggf"].to_list() == dfgfall["loggf"].to_list()


def test_assign_missing_j_changes_no_doubtful_row():
    """A row keeps J = 0.0 if the other J, the line type or the label leaves a doubt."""
    # Y II: z3P has J = 0.0 on this row. That J can be a missing J too, unless another row gives z3P J = 0.
    rows = [
        (840.213, 1.0, "d5s a3D", 32283.403, 2.0, "s5p y3P", -1.52),
        (840.213, 0.0, "d5s a3D", 23445.046, 0.0, "s5p z3P", -1.27),
    ]
    dfgfall = kurucz_whole_lines(rows)
    assert readkuruczdata.assign_missing_j(dfgfall, 38, io.StringIO()).equals(dfgfall)
    dfgfall = kurucz_whole_lines([*rows, (14018.26, 1.0, "4d2 a3P", 23445.046, 0.0, "s5p z3P", -0.1)])
    assert readkuruczdata.assign_missing_j(dfgfall, 38, io.StringIO())["j_lower"].to_list() == [1.0, 1.0, 1.0]

    # 5s 2S and 4d 2D are both even, so the line is not an E1 line, and delta J can be 2
    dfgfall = kurucz_whole_lines(
        [
            (0.0, 0.5, "5s 2S", 14555.9, 1.5, "4d 2D", -7.0),
            (0.0, 0.5, "5s 2S", 14555.9, 0.0, "4d 2D", -8.0),
        ]
    )
    assert readkuruczdata.assign_missing_j(dfgfall, 37, io.StringIO()).equals(dfgfall)

    # "p25s" can be p2 5s (even) or p 25s (odd), so the label gives no parity
    dfgfall = kurucz_whole_lines(
        [
            (0.0, 0.5, "5s 2S", 30000.0, 1.5, "p25s 2D", -1.0),
            (0.0, 0.5, "5s 2S", 30000.0, 0.0, "p25s 2D", -2.0),
        ]
    )
    assert readkuruczdata.assign_missing_j(dfgfall, 39, io.StringIO()).equals(dfgfall)

    # an isotope component keeps its J
    dfgfall = kurucz_whole_lines(
        [
            (14555.9, 1.5, "4d 2D", 60991.7, 2.5, "4f 2F", 0.318),
            (60991.7, 0.0, "4f 2F", 78688.8, 1.5, "8d 2D", -1.618),
        ]
    ).with_columns(isotope=pl.Series([0, 88]))
    assert readkuruczdata.assign_missing_j(dfgfall, 37, io.StringIO()).equals(dfgfall)


def test_kurucz_label_parity():
    """The parity of a Kurucz label comes from a "*" or from its orbitals, and an unclear label gives none."""
    parities = {
        label: readkuruczdata.kurucz_label_parity(label)
        for label in ("4f 2F", "8d 2D", "s5p z3P", "d25s b2D", "3p3 4S", "fd7s *4D", "3s *5S", "p25s e2D", "uncl ??")
    }
    assert parities == {
        "4f 2F": 1,
        "8d 2D": 0,
        "s5p z3P": 1,
        "d25s b2D": 0,
        "3p3 4S": 1,
        "fd7s *4D": 1,
        # O I 2p3 3s: the label leaves out the 2p3 core, and the "*" gives the parity
        "3s *5S": 1,
        "p25s e2D": None,
        "uncl ??": None,
    }


def test_readkuruczdata_fixes_only_a_missing_j(monkeypatch):
    """A Kurucz level with J = 0.0 takes a J, and a level with another impossible J keeps it with a warning."""
    from artisatomic.base import IonLog

    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", PYDIR / ".." / "atomic-data-kurucz" / "test_sample")

    # Y II: d5s a3D has J = 0.0 on a line to z3P J = 0. d5d e3G has J = 2 on a line to y3P J = 2.
    # A J that is not 0.0 can come from a wrong label, so it stays.
    flog = IonLog(io.StringIO())
    _, dflevels, _ = readkuruczdata.read_levels_and_transitions(39, 2, flog)
    assert dflevels.filter(pl.col("energyabovegsinpercm") == 840.213)["j"].to_list() == [1.0]
    assert dflevels.filter(pl.col("energyabovegsinpercm") == 59179.554)["j"].to_list() == [2.0, 3.0]
    assert any("The reader changes only J = 0.0, so it keeps this J." in line for line in flog.comments["adata"])

    # Y I: "uncl ??" has the energy of d25s b2D J = 3/2, but no LS term. 5s2 6s has no 2D term, so the
    # label "s26s e2D" is wrong, and the reader keeps the J = 1/2.
    flog = IonLog(io.StringIO())
    _, dflevels, _ = readkuruczdata.read_levels_and_transitions(39, 1, flog)
    assert dflevels.filter(pl.col("energyabovegsinpercm") == 15994.045)["j"].to_list() == [0.0, 1.5]
    assert dflevels.filter(pl.col("energyabovegsinpercm") == 31671.539)["j"].to_list() == [0.5]
    assert any("(the first of 2 such lines in the log file)" in line for line in flog.comments["adata"])


def test_label_term_regex_reads_only_a_clear_term():
    """The term range applies only to a label that ends with a clear LS term."""
    terms = {
        label: match.groups() if (match := readkuruczdata.label_term_regex.search(label)) else None
        for label in ("d5s a3D", "s4p *3P", "B(1D)2F 2", "3s3P7s 24P", "(3F)9p 2F?", "4f  2F")
    }
    assert terms == {
        "d5s a3D": ("3", "D"),
        "s4p *3P": ("3", "P"),
        "B(1D)2F 2": ("2", "F"),
        "3s3P7s 24P": None,
        "(3F)9p 2F?": None,
        "4f  2F": ("2", "F"),
    }


def write_floers25_lanthanum_files(tmp_path: Path, transitionfiles: dict[str, str]) -> None:
    """Write the levels file of La II and a per-type transitions file for each name suffix, with its types."""
    header = "Test table\n--\n--\n--\n"
    (tmp_path / "57LaII_levels_calib.txt").write_text(
        header + " Index Energy J Parity Configuration\n 0 0.0 0 0 5d1\n 1 100.0 1 1 5p1\n"
    )
    for suffix, transitiontypes in transitionfiles.items():
        rows = "".join(
            f" 0 1 1.0e+06 {transitiontype} 1000.00 100000.00\n" for transitiontype in transitiontypes.split()
        )
        (tmp_path / f"57LaII_transitions_calib_{suffix}.txt").write_text(
            header + " Lower Upper A Type E_Transition WV_Transition\n" + rows
        )


def test_readfloers25data_skips_a_sync_copy_of_a_pertype_file(monkeypatch, tmp_path):
    """A copy such as "..._E1 (1).txt" is not one more transition type, so its A values must not add to the original."""
    from artisatomic import readfloers25data
    from artisatomic.base import IonLog

    write_floers25_lanthanum_files(tmp_path, {"E1": "E1", "E1 (1)": "E1"})
    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(readfloers25data, "floers_data_folder", tmp_path)
    flog = IonLog(io.StringIO())
    _, _, dftransitions = readfloers25data.read_levels_and_transitions(57, 2, flog, calibrated=True, withforbidden=True)
    assert dftransitions["A"].to_list() == [1.0e6]
    assert (
        f"WARNING: The reader skipped the file {tmp_path.name}/57LaII_transitions_calib_E1 (1).txt, because its name"
        " does not end with the transition types of the file."
    ) in flog.comments["transitiondata"]


@pytest.mark.parametrize(
    ("transitionfiles", "message"),
    [
        # a copy with a valid name
        ({"E1": "E1", "E12": "E1"}, "E1.txt and 57LaII_transitions_calib_E12.txt both hold transitions of the type E1"),
        # a file of two types beside a file of one of them
        (
            {"E2M1": "E2 M1", "M1": "M1"},
            "E2M1.txt and 57LaII_transitions_calib_M1.txt both hold transitions of the type M1",
        ),
    ],
)
def test_readfloers25data_stops_for_a_type_in_two_files(monkeypatch, tmp_path, transitionfiles, message):
    """The A values of one transition type must come from one file only."""
    from artisatomic import readfloers25data

    write_floers25_lanthanum_files(tmp_path, transitionfiles)
    monkeypatch.setattr(readfloers25data, "get_basepath", lambda **_kwargs: tmp_path)
    with pytest.raises(ValueError, match=re.escape(message)):
        readfloers25data.read_levels_and_transitions(57, 2, io.StringIO(), calibrated=True, withforbidden=True)


def test_floers25uncalib_source_line_names_the_private_data(monkeypatch, tmp_path):
    """The floers25uncalib handler reads the private directory first, and only the public data is on Zenodo."""
    from artisatomic import readfloers25data
    from artisatomic.iondata import handlers

    private = tmp_path / "OutputFiles_withforbidden"
    public = tmp_path / "OutputFiles"
    private.mkdir()
    public.mkdir()
    monkeypatch.setattr(readfloers25data, "get_basepath", lambda withforbidden: private if withforbidden else public)
    monkeypatch.setattr(readfloers25data, "TESTMODE", False)
    description = handlers["floers25uncalib"].description
    assert not isinstance(description, str)

    (public / "57LaIII_levels_uncalib.txt").write_text("", encoding="utf-8")
    assert description(57, 3) == readfloers25data.description.format(variant="uncalibrated")

    (private / "57LaIII_levels_uncalib.txt").write_text("", encoding="utf-8")
    assert description(57, 3) == readfloers25data.description_uncalibrated_withforbidden
    assert "It is not public" in readfloers25data.description_uncalibrated_withforbidden


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("-nphixspoints", "0"),
        ("-nphixspoints", "-3"),
        ("-phixsnuincrement", "0"),
        ("-optimaltemperature", "0"),
        ("-optimaltemperature", "-1"),
        ("-electrontemperature", "0"),
        ("-phixsnuincrement", "inf"),
    ],
)
def test_main_rejects_a_phixs_option_that_is_not_positive(tmp_path, monkeypatch, capsys, option, value):
    """A bad value must stop the run before the run empties the output files of an earlier run."""
    from artisatomic.cli import main

    monkeypatch.chdir(tmp_path)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    (outputfolder / "adata.txt").write_text("the output of an earlier run\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-output_folder", str(outputfolder), option, value])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    # The message is the last line, with no traceback. With colour output, argparse puts colour
    # codes between "error:" and the message.
    error = capsys.readouterr().err
    assert f"{option} must be a finite number more than 0" in error.splitlines()[-1]
    assert "Traceback" not in error
    assert (outputfolder / "adata.txt").read_text(encoding="utf-8") == "the output of an earlier run\n"


def cli_run_with_stub_writer(
    tmp_path, monkeypatch, *, fail: bool = False, failmove: str | None = None, extraargs: tuple[str, ...] = ()
) -> Path:
    """Run main() of the CLI with a stub writer.

    The writer writes adata.txt, transitiondata.txt and a log line, and then fails if fail is True.
    If failmove is a file name, the move of that new file into the output folder fails.
    """
    from artisatomic import cli
    from artisatomic.base import log_path

    # main() moves the files of atomic-data-qub of the repository, which a test must not do
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)

    def write_files(_ion_handlers, args):
        for filename in ("adata.txt", "transitiondata.txt"):
            Path(args.output_folder, filename).write_text("the output of the new run\n", encoding="utf-8")
        log_path(args.output_folder).write_text("the log of the new run\n", encoding="utf-8")
        if fail:
            msg = "the reader failed"
            raise ValueError(msg)

    original_replace = Path.replace

    def replace(self, target):
        if failmove is not None and self.name == failmove and self.parent.name.startswith(".artisatomic_run_"):
            msg = "the move failed"
            raise OSError(msg)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "get_builtin_ion_handlers", lambda **_kwargs: [(26, [(1, "cmfgen")])])
    # the stub writer reads no CMFGEN file, so the test needs no CMFGEN data set
    monkeypatch.setattr(readhillierdata, "check_data_folder", lambda: None)
    monkeypatch.setattr(cli, "write_files", write_files)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir(exist_ok=True)
    for filename in ("adata.txt", "phixsdata_v2.txt", "artisatomiclog.txt"):
        (outputfolder / filename).write_text("the output of an earlier run\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-output_folder", str(outputfolder), *extraargs])
    if fail:
        with pytest.raises(ValueError, match="the reader failed"):
            cli.main()
    elif failmove is not None:
        with pytest.raises(OSError, match="the move failed"):
            cli.main()
    else:
        cli.main()
    # the work folder is gone in each case
    assert sorted(path.name for path in outputfolder.iterdir() if path.name.startswith(".")) == []
    return outputfolder


def test_cli_keeps_the_earlier_output_when_the_run_fails(tmp_path, monkeypatch, capsys):
    """A failed run must leave the output of the earlier run, and keep its own log under a different name."""
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch, fail=True)
    for filename in ("adata.txt", "phixsdata_v2.txt", "artisatomiclog.txt"):
        assert (outputfolder / filename).read_text(encoding="utf-8") == "the output of an earlier run\n"
    assert (outputfolder / "artisatomiclog_failed.txt").read_text(encoding="utf-8") == (
        "the log of the new run\nERROR: The run stopped with ValueError: the reader failed\n"
    )
    assert "The output folder keeps the files of the earlier run. See artisatomiclog_failed.txt." in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize("haslog", [True, False])
def test_discard_run_names_only_the_files_that_exist(tmp_path, capsys, haslog):
    """A first run that fails has no earlier output. It names the failed log only if there is one."""
    from artisatomic import cli

    workfolder = tmp_path / "work"
    workfolder.mkdir()
    if haslog:
        (workfolder / "artisatomiclog.txt").write_text("", encoding="utf-8")
    cli.discard_run(workfolder, tmp_path, ValueError("a bad count"))
    expected = "The run failed. See artisatomiclog_failed.txt.\n" if haslog else "The run failed.\n"
    assert capsys.readouterr().out == expected
    assert [path.name for path in tmp_path.iterdir()] == (["artisatomiclog_failed.txt"] if haslog else [])


def test_cli_restores_the_earlier_output_when_a_move_fails(tmp_path, monkeypatch):
    """A failed move after two good moves must not leave a mix of the files of two runs."""
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch, failmove="transitiondata.txt")
    for filename in ("adata.txt", "phixsdata_v2.txt", "artisatomiclog.txt"):
        assert (outputfolder / filename).read_text(encoding="utf-8") == "the output of an earlier run\n"
    assert not (outputfolder / "transitiondata.txt").exists()
    assert (outputfolder / "artisatomiclog_failed.txt").read_text(encoding="utf-8") == (
        "the log of the new run\nERROR: The run stopped with OSError: the move failed\n"
    )


def test_install_files_moves_nothing_if_a_folder_has_the_name_of_an_output_file(tmp_path):
    """A folder of the user at the path of an output file must not go into the folder that the cleanup removes."""
    from artisatomic import cli

    outputfolder = tmp_path / "artis_files"
    workfolder = outputfolder / ".artisatomic_run_test"
    workfolder.mkdir(parents=True)
    for filename in ("adata.txt", "transitiondata.txt"):
        (workfolder / filename).write_text("the output of the new run\n", encoding="utf-8")
    (outputfolder / "adata.txt").mkdir()
    (outputfolder / "adata.txt" / "thesis.tex").write_text("a file of the user\n", encoding="utf-8")
    (outputfolder / "transitiondata.txt").write_text("the output of an earlier run\n", encoding="utf-8")

    with pytest.raises(IsADirectoryError, match=r"holds a folder with the name of an output file: adata\.txt\."):
        cli.install_files(workfolder, outputfolder)

    assert (outputfolder / "adata.txt" / "thesis.tex").read_text(encoding="utf-8") == "a file of the user\n"
    assert (outputfolder / "transitiondata.txt").read_text(encoding="utf-8") == "the output of an earlier run\n"
    assert sorted(path.name for path in outputfolder.iterdir()) == [
        ".artisatomic_run_test",
        "adata.txt",
        "transitiondata.txt",
    ]
    assert sorted(path.name for path in workfolder.iterdir()) == ["adata.txt", "transitiondata.txt"]

    # --nophixs writes no phixsdata_v2.txt, and the install still moves the earlier one
    (outputfolder / "adata.txt" / "thesis.tex").unlink()
    (outputfolder / "adata.txt").rmdir()
    (outputfolder / "phixsdata_v2.txt").mkdir()
    with pytest.raises(IsADirectoryError, match=r"phixsdata_v2\.txt"):
        cli.install_files(workfolder, outputfolder)


@pytest.mark.parametrize("foldername", ["transitiondata.txt", "artisatomiclog_failed.txt"])
def test_cli_stops_before_the_run_if_a_folder_has_the_name_of_an_output_file(tmp_path, monkeypatch, capsys, foldername):
    """The run must report such a folder before it reads an ion, and not after hours of work.

    The log of a run that fails is an output file also. A folder with its name would stop
    discard_run() and the cleanup of a good run.
    """
    from artisatomic import cli

    def write_files(_ion_handlers, _args):
        msg = "The check of the output folder must precede the run."
        raise AssertionError(msg)

    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "get_builtin_ion_handlers", lambda **_kwargs: [(26, [(1, "cmfgen")])])
    monkeypatch.setattr(readhillierdata, "check_data_folder", lambda: None)
    monkeypatch.setattr(cli, "write_files", write_files)
    outputfolder = tmp_path / "artis_files"
    (outputfolder / foldername).mkdir(parents=True)
    (outputfolder / foldername / "notes.txt").write_text("a file of the user\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "-output_folder", str(outputfolder)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert f"holds a folder with the name of an output file: {foldername}." in capsys.readouterr().err
    assert [path.name for path in outputfolder.iterdir()] == [foldername]
    assert (outputfolder / foldername / "notes.txt").read_text(encoding="utf-8") == "a file of the user\n"


def test_cli_keeps_the_new_output_when_the_cleanup_fails(tmp_path, monkeypatch, capsys):
    """A failed cleanup after the moves must not stop the run, because the new output is complete."""
    from artisatomic import cli

    def remove_old_log_folder(_outputfolder, **_kwargs: object):
        msg = "the cleanup failed"
        raise OSError(msg)

    monkeypatch.setattr(cli, "remove_old_log_folder", remove_old_log_folder)
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch)
    assert (outputfolder / "adata.txt").read_text(encoding="utf-8") == "the output of the new run\n"
    assert "the cleanup of the output folder failed: the cleanup failed" in capsys.readouterr().out


def test_cli_finishes_the_install_before_a_sigterm_during_the_moves(tmp_path, monkeypatch):
    """A SIGTERM during install_files() must wait for the end of the install and its cleanup.

    The run then stops with SystemExit, and the output folder holds the full output of the new run.
    """
    import os
    import signal

    from artisatomic import cli

    if not hasattr(signal, "SIGTERM") or os.name != "posix":
        pytest.skip("the test sends SIGTERM to its own process")
    original_install_files = cli.install_files

    def install_files(workfolder: Path, outputfolder: Path) -> Path:
        os.kill(os.getpid(), signal.SIGTERM)
        return original_install_files(workfolder, outputfolder)

    monkeypatch.setattr(cli, "install_files", install_files)
    with pytest.raises(SystemExit):
        cli_run_with_stub_writer(tmp_path, monkeypatch)
    outputfolder = tmp_path / "artis_files"
    for filename in ("adata.txt", "transitiondata.txt"):
        assert (outputfolder / filename).read_text(encoding="utf-8") == "the output of the new run\n"
    assert not list(outputfolder.glob(".artisatomic_*"))


def test_cli_holds_a_sigterm_during_the_wait_for_the_output_folder_lock(tmp_path, monkeypatch):
    """A SIGTERM during the wait for the lock must wait for the end of the install also."""
    import os
    import signal
    from contextlib import contextmanager

    from artisatomic import cli

    if not hasattr(signal, "SIGTERM") or os.name != "posix":
        pytest.skip("the test sends SIGTERM to its own process")
    original_lock = cli.output_folder_lock

    @contextmanager
    def lock_after_a_signal(outputfolder: Path):
        os.kill(os.getpid(), signal.SIGTERM)
        with original_lock(outputfolder):
            yield

    monkeypatch.setattr(cli, "output_folder_lock", lock_after_a_signal)
    with pytest.raises(SystemExit):
        cli_run_with_stub_writer(tmp_path, monkeypatch)
    outputfolder = tmp_path / "artis_files"
    for filename in ("adata.txt", "transitiondata.txt"):
        assert (outputfolder / filename).read_text(encoding="utf-8") == "the output of the new run\n"
    assert not list(outputfolder.glob(".artisatomic_*"))


def test_cli_keeps_an_ignored_sighup_ignored():
    """A run under nohup ignores SIGHUP, and the run must not stop at that signal."""
    import signal

    from artisatomic import cli

    if not hasattr(signal, "SIGHUP"):
        pytest.skip("the platform has no SIGHUP")
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with cli.stop_signals_as_exit():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
            signal.raise_signal(signal.SIGHUP)
        # the install of the files holds the signals: an ignored signal stays ignored there also
        with cli.signals_held():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_cli_leaves_a_handler_that_it_cannot_put_back(monkeypatch):
    """A handler from code outside Python has no Python object, so the run must not replace it."""
    import signal

    from artisatomic import cli

    # signal.getsignal() gives None for such a handler, and signal.signal() does not accept None
    monkeypatch.setattr(signal, "getsignal", lambda signum: None if signum == signal.SIGTERM else signal.SIG_DFL)
    assert signal.SIGTERM not in cli.signals_to_take_over(("SIGINT", "SIGTERM"))
    assert signal.SIGINT in cli.signals_to_take_over(("SIGINT", "SIGTERM"))
    assert cli.signals_to_take_over(("SIGNOSUCH",)) == []

    # Python accepts a handler with no hash, for example a callable instance of a class with __eq__
    class HandlerWithNoHash:
        __hash__: None = None

        def __call__(self, signum: int, frame: object) -> None:
            pass

    monkeypatch.setattr(signal, "getsignal", lambda _signum: HandlerWithNoHash())
    assert cli.signals_to_take_over(("SIGTERM",)) == [signal.SIGTERM]


def test_cli_output_folder_lock_gives_no_lock_for_a_folder_that_it_cannot_open(tmp_path, capsys):
    """A folder with no read permission gives a warning and no lock, and the block still runs."""
    import os

    from artisatomic import cli

    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("the test needs a folder that the user cannot read")
    outputfolder = tmp_path / "noread"
    outputfolder.mkdir(mode=0o300)
    ran = False
    try:
        with cli.output_folder_lock(outputfolder):
            ran = True
    finally:
        outputfolder.chmod(0o700)
    assert ran
    assert "gives no lock" in capsys.readouterr().out


def test_cli_holds_a_lock_on_the_output_folder_during_the_moves(tmp_path, monkeypatch):
    """A second run must not change the files of the output folder while the first run moves its files."""
    import fcntl
    import os

    from artisatomic import cli

    original_install_files = cli.install_files
    lockheld = []

    def install_files(workfolder: Path, outputfolder: Path) -> Path:
        folderfd = os.open(outputfolder, os.O_RDONLY)
        try:
            fcntl.flock(folderfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lockheld.append(True)
        finally:
            os.close(folderfd)
        return original_install_files(workfolder, outputfolder)

    monkeypatch.setattr(cli, "install_files", install_files)
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch)
    assert lockheld == [True]
    assert (outputfolder / "adata.txt").read_text(encoding="utf-8") == "the output of the new run\n"


def test_cli_starts_without_fcntl(tmp_path, monkeypatch):
    """Windows has no fcntl. The command must still start, and a run must still write its files."""
    import builtins

    original_import = builtins.__import__

    def import_without_fcntl(name: str, *import_args: t.Any, **import_kwargs: t.Any) -> t.Any:
        if name == "fcntl":
            raise ImportError(name)
        return original_import(name, *import_args, **import_kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_fcntl)
    # a new import of the module, so that an import of fcntl at the top of cli.py fails here also
    from artisatomic import cli

    importlib.reload(cli)
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch)
    assert (outputfolder / "adata.txt").read_text(encoding="utf-8") == "the output of the new run\n"


def test_cli_replaces_the_earlier_output_when_the_run_succeeds(tmp_path, monkeypatch):
    """A run with --nophixs removes phixsdata_v2.txt of the earlier run, because its level ids belong to that run."""
    (tmp_path / "artis_files").mkdir()
    (tmp_path / "artis_files" / "artisatomiclog_failed.txt").write_text("an earlier failure\n", encoding="utf-8")
    outputfolder = cli_run_with_stub_writer(tmp_path, monkeypatch, extraargs=("--nophixs",))
    assert (outputfolder / "adata.txt").read_text(encoding="utf-8") == "the output of the new run\n"
    assert (outputfolder / "artisatomiclog.txt").read_text(encoding="utf-8") == "the log of the new run\n"
    assert not (outputfolder / "phixsdata_v2.txt").exists()
    assert not (outputfolder / "artisatomiclog_failed.txt").exists()


def test_makerecombratefile_keeps_the_old_file_when_an_ion_fails(tmp_path, monkeypatch):
    """A failure at the second ion must leave the recombrates.txt of the earlier run, and no truncated file."""
    from artisatomic import makerecombratefile
    from artisatomic.makerecombratefile import RecombRow

    (tmp_path / "artisatomic").mkdir()
    naharpath = tmp_path / "atomic-data-nahar"
    naharpath.mkdir()
    for name in ("fe1.rrc.txt", "fe2.rrc.txt"):
        (naharpath / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(makerecombratefile, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(
        makerecombratefile,
        "get_composition_data",
        lambda _path: pl.DataFrame({"Z": [26], "lowermost_ion_stage": [1], "uppermost_ion_stage": [3]}),
    )

    def read_rrcfile(filename):
        if Path(filename).name == "fe2.rrc.txt":
            msg = "the file has no header row"
            raise ValueError(msg)
        return [RecombRow(1.0, 2.0, 3.0)]

    monkeypatch.setattr(makerecombratefile, "read_nahar_rrcfile", read_rrcfile)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    (outputfolder / "recombrates.txt").write_text("the rates of an earlier run\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisrecombratefile", "-output_folder", str(outputfolder)])
    with pytest.raises(ValueError, match="no header row"):
        makerecombratefile.main()
    assert (outputfolder / "recombrates.txt").read_text(encoding="utf-8") == "the rates of an earlier run\n"


def test_makerecombratefile_omits_an_ion_with_no_chianti_radiative_parameters(tmp_path, monkeypatch, capsys):
    """ChiantiPy gives zeros for an absent parameter file. A total of zero must not reach recombrates.txt.

    ARTIS scales each cross section of the lower ion to the total rate. A dielectronic rate of
    zero is valid, for example for a bare nucleus, and the ion then keeps its radiative rate.
    """
    from artisatomic import makerecombratefile

    class FakeIon:
        def __init__(self, ionname: str, temperature: np.ndarray) -> None:
            self.ionname = ionname
            self.temperature = temperature

        def rrRate(self) -> None:
            # he_2 has no .rrparams file, so ChiantiPy sets no RrParams and gives zeros
            if self.ionname == "he_3":
                self.RrParams = {"rrtype": 3}
                self.RrRate = {"rate": 1e-10 / self.temperature}
            else:
                self.RrRate = {"rate": np.zeros_like(self.temperature)}

        def drRate(self) -> None:
            self.DrRate = {"rate": np.zeros_like(self.temperature)}

    class FakeChianti:
        ion = FakeIon

    (tmp_path / "artisatomic").mkdir()
    monkeypatch.setattr(makerecombratefile, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(
        makerecombratefile,
        "get_composition_data",
        lambda _path: pl.DataFrame({"Z": [2], "lowermost_ion_stage": [1], "uppermost_ion_stage": [3]}),
    )
    firstions: list[str] = []

    def import_fake_chianti(firstion: str) -> type[FakeChianti]:
        firstions.append(firstion)
        return FakeChianti

    monkeypatch.setattr(makerecombratefile, "import_chianti_core", import_fake_chianti)
    # the test must not read the .trparams files of a CHIANTI database of the computer
    monkeypatch.delenv("XUVTOP", raising=False)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    monkeypatch.setattr("sys.argv", ["makeartisrecombratefile", "-output_folder", str(outputfolder)])
    makerecombratefile.main()

    # the name of a Nahar file has the ion stage after the recombination, so the message gives the name
    assert firstions == ["Z=2 He ion stage 2 (he1.rrc*.txt)"]
    lines = (outputfolder / "recombrates.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "2 3 81"
    assert len(lines) == 82
    logtemperature, lown, total = lines[1].split()
    assert (logtemperature, lown) == ("1.0", "-1.0")
    assert float(total) == pytest.approx(1e-11, rel=1e-12, abs=0)
    assert all(float(line.split()[2]) > 0.0 for line in lines[1:])
    output = capsys.readouterr().out
    assert "WARNING: CHIANTI has no radiative recombination parameters for Z=2 He ion stage 2." in output
    assert "1 ions have no rates in recombrates.txt" in output


class FakeChiantiIon:
    """A stand-in for the ion class of ChiantiPy, which sets RrParams and DrParams as the library does.

    The constructor of the library sets each attribute only if the parameter file exists. The
    value is None for a fit type that the library does not know, and the rate method then fails.
    """

    # the parameters of each ion name. An ion name that is not a key has no parameter file.
    rrparams: t.ClassVar[dict[str, dict[str, int] | None]] = {}
    drparams: t.ClassVar[dict[str, dict[str, int] | None]] = {}

    def __init__(self, ionname: str, temperature: np.ndarray) -> None:
        """Set the parameters of each process that has a parameter file."""
        self.temperature = temperature
        # through __dict__: the attributes exist only for an ion with a parameter file
        if ionname in self.rrparams:
            self.__dict__["RrParams"] = self.rrparams[ionname]
        if ionname in self.drparams:
            self.__dict__["DrParams"] = self.drparams[ionname]

    def rrRate(self) -> None:
        """Set the radiative rate, which is zero with no parameter file."""
        rate = np.zeros_like(self.temperature)
        if "RrParams" in self.__dict__:
            # the library evaluates the fit type of None here, which is a TypeError
            rate = 1e-10 / self.temperature * self.__dict__["RrParams"]["rrtype"]
        self.RrRate = {"rate": rate}

    def drRate(self) -> None:
        """Set the dielectronic rate, which is zero with no parameter file."""
        rate = np.zeros_like(self.temperature)
        if "DrParams" in self.__dict__:
            rate = 1e-11 / self.temperature * self.__dict__["DrParams"]["drtype"]
        self.DrRate = {"rate": rate}


def fake_chianti(rrparams: dict[str, dict[str, int] | None], drparams: dict[str, dict[str, int] | None]) -> type:
    """Give a stand-in for the ChiantiPy core module, with these parameters for each ion name."""

    class Ion(FakeChiantiIon):
        pass

    Ion.rrparams = rrparams
    Ion.drparams = drparams

    class FakeChianti:
        ion = Ion

    return FakeChianti


def test_chianti_total_rates_gives_the_reason_for_each_absent_rate():
    """ChiantiPy gives zeros for an absent file, and it fails for a fit type that it does not know.

    The function must give no rates and the reason for the radiative part. For the dielectronic
    part, it must give the radiative rate and the reason, but no reason for a bare nucleus.
    """
    from artisatomic.makerecombratefile import chianti_total_rates

    temperatures = np.array([1e4])
    ch = fake_chianti(
        rrparams={
            "fe_2": {"rrtype": 1},
            "fe_3": None,
            "he_2": {"rrtype": 3},
            "he_3": {"rrtype": 3},
            "o_3": {"rrtype": 2},
        },
        drparams={"fe_2": {"drtype": 1}, "o_3": None},
    )

    rates = chianti_total_rates(ch, 26, 2, temperatures)
    assert rates.total == pytest.approx([1e-14 + 1e-15], rel=1e-12, abs=0)
    assert (rates.no_radiative_reason, rates.no_dielectronic_reason) == ("", "")

    # fe_3 has a file with a fit type that ChiantiPy does not know, and fe_4 has no file
    rates = chianti_total_rates(ch, 26, 3, temperatures)
    assert rates.total is None
    assert rates.no_radiative_reason == "ChiantiPy does not know the fit type of the radiative recombination parameters"
    rates = chianti_total_rates(ch, 26, 4, temperatures)
    assert rates.total is None
    assert rates.no_radiative_reason == "CHIANTI has no radiative recombination parameters"

    # He III is a bare nucleus, and He II is not
    rates = chianti_total_rates(ch, 2, 3, temperatures)
    assert rates.total == pytest.approx([3e-14], rel=1e-12, abs=0)
    assert not rates.no_dielectronic_reason
    rates = chianti_total_rates(ch, 2, 2, temperatures)
    assert rates.total == pytest.approx([3e-14], rel=1e-12, abs=0)
    assert rates.no_dielectronic_reason == "CHIANTI has no dielectronic recombination parameters"

    rates = chianti_total_rates(ch, 8, 3, temperatures)
    assert rates.total == pytest.approx([2e-14], rel=1e-12, abs=0)
    assert (
        rates.no_dielectronic_reason
        == "ChiantiPy does not know the fit type of the dielectronic recombination parameters"
    )


def test_makerecombratefile_stops_with_one_line_if_xuvtop_is_not_set(tmp_path, monkeypatch, capsys):
    """ChiantiPy imports without XUVTOP and then fails with a KeyError, so the command gives the advice first."""
    from artisatomic import makerecombratefile

    chianti_core = object()
    monkeypatch.setitem(sys.modules, "ChiantiPy.core", chianti_core)
    monkeypatch.setattr(
        makerecombratefile,
        "get_composition_data",
        lambda _path: pl.DataFrame({"Z": [2], "lowermost_ion_stage": [1], "uppermost_ion_stage": [2]}),
    )
    monkeypatch.setattr(makerecombratefile, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.delenv("XUVTOP", raising=False)
    monkeypatch.setattr("sys.argv", ["makeartisrecombratefile", "-output_folder", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        makerecombratefile.main()
    assert exit_info.value.code == 2
    assert "The environment variable XUVTOP is not set." in capsys.readouterr().err.splitlines()[-1]
    monkeypatch.setenv("XUVTOP", str(tmp_path))
    assert makerecombratefile.import_chianti_core("Z=2 He ion stage 2") is chianti_core


def test_makerecombratefile_gives_a_warning_for_each_ion_with_an_absent_rate(tmp_path, monkeypatch, capsys):
    """The command names each ion with no rates, and each ion whose rate is the radiative rate only."""
    from artisatomic import makerecombratefile

    ch = fake_chianti(
        rrparams={"fe_2": {"rrtype": 1}, "fe_3": None, "fe_5": {"rrtype": 2}}, drparams={"fe_5": {"drtype": 1}}
    )
    (tmp_path / "artisatomic").mkdir()
    monkeypatch.setattr(makerecombratefile, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(
        makerecombratefile,
        "get_composition_data",
        lambda _path: pl.DataFrame({"Z": [26], "lowermost_ion_stage": [1], "uppermost_ion_stage": [5]}),
    )
    monkeypatch.setattr(makerecombratefile, "import_chianti_core", lambda _firstion: ch)
    # with no XUVTOP, the command finds no .trparams file, and each ion takes the sum of ChiantiPy
    monkeypatch.delenv("XUVTOP", raising=False)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    monkeypatch.setattr("sys.argv", ["makeartisrecombratefile", "-output_folder", str(outputfolder)])
    makerecombratefile.main()

    lines = (outputfolder / "recombrates.txt").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if len(line.split()) == 3 and line.startswith("26 ")] == ["26 2 81", "26 5 81"]
    output = capsys.readouterr().out
    assert "takes its rates from CHIANTI, if CHIANTI has them." in output
    # fe_2 has no dielectronic parameters, fe_5 has the two sets, and an ion with no block has no source line
    assert [line for line in output.splitlines() if line.startswith("  source: ")] == [
        "  source: ChiantiPy, the radiative rate only",
        "  source: ChiantiPy, the sum of the radiative and the dielectronic rate",
    ]
    assert (
        "WARNING: CHIANTI has no dielectronic recombination parameters for Z=26 Fe ion stage 2."
        " Its rate in recombrates.txt is the radiative rate only." in output
    )
    assert (
        "WARNING: ChiantiPy does not know the fit type of the radiative recombination parameters for"
        " Z=26 Fe ion stage 3. recombrates.txt gives no rates for this ion." in output
    )
    assert (
        "WARNING: 1 ions have no rates in recombrates.txt. CHIANTI has no radiative recombination parameters"
        " for them: Z=26 Fe ion stage 4." in output
    )
    assert (
        "WARNING: 1 ions have no rates in recombrates.txt. ChiantiPy does not know the fit type of the"
        " radiative recombination parameters for them: Z=26 Fe ion stage 3." in output
    )
    assert "WARNING: 1 ions have the radiative rate only in recombrates.txt" in output
    assert "ion stage 5" not in output


def write_trparams(xuvtop: Path, ionname: str, rows: list[tuple[float, float]], count: int | None = None) -> Path:
    """Write a file in the CHIANTI format of total recombination rates, at its place in the database folder."""
    iondir = xuvtop / ionname.split("_", maxsplit=1)[0] / ionname
    iondir.mkdir(parents=True)
    trparamsfile = iondir / f"{ionname}.trparams"
    trparamsfile.write_text(
        f"{len(rows) if count is None else count:5d}\n"
        + "".join(f"{temperature:12.4e}{rate:12.4e}\n" for temperature, rate in rows)
        + f"-1\n%file:  {ionname}.trparams\n%total recombination rate coefficients\n"
        "   %recombination rates: the reference of the test\n produced for a test\n-1\n",
        encoding="utf-8",
    )
    return trparamsfile


# the tests do not need a grid of 0.1 dex. The last row continues the row before it with T^-1.5,
# as the CHIANTI files with 62 rows do
trparams_test_rows = [(1e1, 1e-10), (1e4, 4e-12), (1e7, 2e-14), (1e9, 2e-17)]


def test_read_chianti_trparams_gives_the_rows_and_the_comment(tmp_path, monkeypatch):
    """The reader gives the temperatures, the rates and the comment lines, and it finds the file through XUVTOP."""
    from artisatomic.makerecombratefile import find_chianti_trparams_file
    from artisatomic.makerecombratefile import read_chianti_trparams

    trparamsfile = write_trparams(tmp_path, "fe_3", trparams_test_rows)
    # the comment stops at the second line with -1
    with trparamsfile.open("a", encoding="utf-8") as fileout:
        fileout.write("a line after the comment\n")
    monkeypatch.delenv("XUVTOP", raising=False)
    assert find_chianti_trparams_file(26, 3) is None
    # the name of the file is the ion before the recombination
    monkeypatch.setenv("XUVTOP", str(tmp_path))
    assert find_chianti_trparams_file(26, 3) == trparamsfile
    assert find_chianti_trparams_file(26, 2) is None

    table = read_chianti_trparams(trparamsfile)
    assert table.temperatures.tolist() == [1e1, 1e4, 1e7, 1e9]
    assert table.rates.tolist() == [1e-10, 4e-12, 2e-14, 2e-17]
    assert table.comment == [
        "file:  fe_3.trparams",
        "total recombination rate coefficients",
        "recombination rates: the reference of the test",
        "produced for a test",
    ]


@pytest.mark.parametrize(
    ("rows", "count", "message"),
    [
        # the count line gives more rows than the file has, so the reader takes the line -1 as a row
        (trparams_test_rows, 5, "does not have 5 rows of a temperature and a rate before a line with -1"),
        (trparams_test_rows, 3, "does not have 3 rows of a temperature and a rate before a line with -1"),
        (trparams_test_rows, 0, "does not have 0 rows"),
        ([(1e1, 1e-10), (1e4, 4e-12), (1e4, 2e-14)], None, "or temperatures that do not increase"),
        ([(1e1, 1e-10), (1e4, 0.0)], None, "a value that is not a positive finite number"),
        ([(1e1, 1e-10), (1e4, float("nan"))], None, "a value that is not a positive finite number"),
    ],
)
def test_read_chianti_trparams_stops_for_a_bad_file(tmp_path, rows, count, message):
    """A bad table must stop the run. The sum of ChiantiPy must not replace the table.

    The sum is a different data set.
    """
    from artisatomic.makerecombratefile import read_chianti_trparams

    trparamsfile = write_trparams(tmp_path, "fe_3", rows, count)
    with pytest.raises(ValueError, match=message):
        read_chianti_trparams(trparamsfile)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "does not start with a count line and that count of rows of numbers"),
        ("    2\n 1.0e+01 x\n 1.0e+02 1.0e-11\n-1\n", "does not start with a count line and that count of rows"),
        ("    0\n-1\n", "does not have 0 rows"),
        ("    2\n 1.0e+01 1.0e-10 5.0\n 1.0e+02 1.0e-11\n-1\n", "does not have 2 rows"),
        ("    2\n 1.0e+01\n 1.0e+02 1.0e-11\n-1\n", "does not have 2 rows"),
        # the file ends before the second row
        ("    2\n 1.0e+01 1.0e-10\n", "does not have 2 rows"),
        ("    2\n 1.0e+01 1.0e-10\n inf 1.0e-11\n-1\n", "a value that is not a positive finite number"),
        ("    2\n 1.0e+01 inf\n 1.0e+02 1.0e-11\n-1\n", "a value that is not a positive finite number"),
        ("    2\n 0.0 1.0e-10\n 1.0e+02 1.0e-11\n-1\n", "a value that is not a positive finite number"),
    ],
)
def test_read_chianti_trparams_stops_for_each_bad_item(tmp_path, text, message):
    """Each check of the reader stops the run: the count line, the length of a row, and the range of a value."""
    from artisatomic.makerecombratefile import read_chianti_trparams

    trparamsfile = tmp_path / "fe_3.trparams"
    trparamsfile.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_chianti_trparams(trparamsfile)


def test_find_chianti_trparams_file_gives_a_link_with_no_target(tmp_path, monkeypatch):
    """A link with no target must stop the run in the reader. The sum of ChiantiPy must not replace the file."""
    from artisatomic.makerecombratefile import find_chianti_trparams_file
    from artisatomic.makerecombratefile import read_chianti_trparams

    iondir = tmp_path / "fe" / "fe_3"
    iondir.mkdir(parents=True)
    trparamsfile = iondir / "fe_3.trparams"
    trparamsfile.symlink_to(iondir / "absent.trparams")
    monkeypatch.setenv("XUVTOP", str(tmp_path))
    assert find_chianti_trparams_file(26, 3) == trparamsfile
    with pytest.raises(FileNotFoundError, match=r"fe_3\.trparams"):
        read_chianti_trparams(trparamsfile)


def test_interpolate_total_rates_is_linear_in_the_logarithms_and_does_not_extrapolate():
    """The rate between two points follows the power law through them, and a grid point outside the table gets no rate."""
    from artisatomic.makerecombratefile import interpolate_total_rates
    from artisatomic.makerecombratefile import TotalRateTable

    arr_logT = np.arange(1.0, 9.1, 0.1)
    table = TotalRateTable(np.array([1e1, 1e4, 1e7, 1e9]), np.array([1e-10, 4e-12, 2e-14, 2e-17]), [])
    covered_logT, total = interpolate_total_rates(table, arr_logT)
    # arange() ends above 9.0 by a rounding error, and that grid point still has the rate of 1e9 K
    assert covered_logT.tolist() == arr_logT.tolist()
    assert total[[0, 30, 60, 80]] == pytest.approx([1e-10, 4e-12, 2e-14, 2e-17], rel=1e-12, abs=0)
    # T^-1.5 from 1e7 K to 1e9 K
    assert total[70] == pytest.approx(2e-14 * 10**-1.5, rel=1e-12, abs=0)
    assert total[15] == pytest.approx(1e-10 * (4e-12 / 1e-10) ** 0.5, rel=1e-12, abs=0)

    # a file gives a grid point with four digits: 1.2590e+01 stands for 10^1.1, and 1.9950e+06 for 10^6.3
    table = TotalRateTable(np.array([1.2590e1, 1e4, 1.9950e6]), np.array([1e-10, 4e-12, 2e-14]), [])
    covered_logT, total = interpolate_total_rates(table, arr_logT)
    assert covered_logT.tolist() == arr_logT[1:54].tolist()
    assert (total[0], total[-1]) == pytest.approx((1e-10, 2e-14), rel=1e-12, abs=0)

    # 1.2880e+01 is above 10^1.1 by 0.01 in log10(T), and 1.9500e+06 is below 10^6.3 by 0.01
    table = TotalRateTable(np.array([1.2880e1, 1e4, 1.9500e6]), np.array([1e-10, 4e-12, 2e-14]), [])
    covered_logT, _total = interpolate_total_rates(table, arr_logT)
    assert covered_logT.tolist() == arr_logT[2:53].tolist()


def run_makerecombratefile(tmp_path: Path, monkeypatch, ch: type | None, uppermost_ion_stage: int) -> list[str]:
    """Run makeartisrecombratefile for the iron ions to uppermost_ion_stage, and give the lines of recombrates.txt.

    With no stand-in for ChiantiPy, the run fails if it needs ChiantiPy.
    """
    from artisatomic import makerecombratefile

    def import_chianti_core(firstion: str) -> type:
        if ch is None:
            msg = f"the run needs ChiantiPy for {firstion}"
            raise AssertionError(msg)
        return ch

    (tmp_path / "artisatomic").mkdir()
    monkeypatch.setattr(makerecombratefile, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(
        makerecombratefile,
        "get_composition_data",
        lambda _path: pl.DataFrame(
            {"Z": [26], "lowermost_ion_stage": [1], "uppermost_ion_stage": [uppermost_ion_stage]}
        ),
    )
    monkeypatch.setattr(makerecombratefile, "import_chianti_core", import_chianti_core)
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir(exist_ok=True)
    monkeypatch.setattr("sys.argv", ["makeartisrecombratefile", "-output_folder", str(outputfolder)])
    makerecombratefile.main()
    return (outputfolder / "recombrates.txt").read_text(encoding="utf-8").splitlines()


def test_makerecombratefile_takes_the_trparams_rates_in_place_of_the_chiantipy_sum(tmp_path, monkeypatch, capsys):
    """An ion with a .trparams file takes the total rates of that file, as the CHIANTI routine recomb_rate.pro does.

    The order of the sources is the Nahar file, the .trparams file, and the sum of ChiantiPy. For
    each ion in recombrates.txt, the command prints the source in the terminal.
    """
    xuvtop = tmp_path / "dbase"
    for ionname in ("fe_2", "fe_3"):
        trparamsfile = write_trparams(xuvtop, ionname, trparams_test_rows)
    # the command prints a comment line in ASCII, so a stdout with an ASCII encoding does not stop the run
    trparamsfile.write_text(
        trparamsfile.read_text(encoding="utf-8").replace("\n-1\n%file:", "\n-1\n%the rates of Fl\u00f6rs\n%file:"),
        encoding="utf-8",
    )
    monkeypatch.setenv("XUVTOP", str(xuvtop))
    naharpath = tmp_path / "atomic-data-nahar"
    naharpath.mkdir()
    (naharpath / "fe1.rrc.txt").write_text(
        "TOTAL RECOMBINATION RATE\n\n\n  log(T)  RRC(low n)  RRC(total)\n  1.0  2.0e-11  3.0e-11\n", encoding="utf-8"
    )
    # ChiantiPy does not know the fit type of fe_3, which must give no warning for an ion with a .trparams file
    ch = fake_chianti(rrparams={"fe_3": None, "fe_4": {"rrtype": 1}}, drparams={"fe_4": {"drtype": 1}})

    lines = run_makerecombratefile(tmp_path, monkeypatch, ch, uppermost_ion_stage=4)
    assert [line for line in lines if line.startswith("26 ")] == ["26 2 1", "26 3 81", "26 4 81"]
    assert lines[1] == "1.0 2e-11 3e-11"
    fe3 = lines[lines.index("26 3 81") + 1 : lines.index("26 4 81")]
    assert fe3[0].split()[:2] == ["1.0", "-1.0"]
    assert [float(fe3[index].split()[2]) for index in (0, 30, 60, 70, 80)] == pytest.approx(
        [1e-10, 4e-12, 2e-14, 2e-14 * 10**-1.5, 2e-17], rel=1e-12, abs=0
    )
    # the stand-in gives 1e-10 / T + 1e-11 / T for fe_4
    assert float(lines[lines.index("26 4 81") + 1].split()[2]) == pytest.approx(1.1e-11, rel=1e-12, abs=0)

    output = capsys.readouterr().out
    assert f"  source: Nahar file {naharpath / 'fe1.rrc.txt'}" in output
    assert (
        f"  source: {xuvtop / 'fe' / 'fe_3' / 'fe_3.trparams'}, the CHIANTI file of total recombination rates" in output
    )
    assert "    recombination rates: the reference of the test" in output
    assert "    the rates of Flors" in output
    assert "fe_2.trparams" not in output
    assert "  source: ChiantiPy, the sum of the radiative and the dielectronic rate" in output
    assert (
        "Count of the ions from each source: 1 from Nahar files, 1 from CHIANTI .trparams files, 1 from ChiantiPy"
        in output
    )
    assert "WARNING" not in output


def test_makerecombratefile_needs_no_chiantipy_when_each_ion_has_a_trparams_file(tmp_path, monkeypatch, capsys):
    """The command imports ChiantiPy only for an ion with no Nahar file and no .trparams file.

    A table that does not cover the grid gives rates only at the grid points that it covers, with a warning.
    """
    xuvtop = tmp_path / "dbase"
    write_trparams(xuvtop, "fe_2", trparams_test_rows)
    write_trparams(xuvtop, "fe_3", [(1e2, 1e-11), (1e4, 4e-12), (1e6, 1e-13)])
    monkeypatch.setenv("XUVTOP", str(xuvtop))

    lines = run_makerecombratefile(tmp_path, monkeypatch, None, uppermost_ion_stage=3)
    assert [line for line in lines if line.startswith("26 ")] == ["26 2 81", "26 3 41"]
    fe3 = lines[lines.index("26 3 41") + 1 :]
    assert (fe3[0].split()[0], fe3[-1].split()[0]) == ("2.0", "6.0")
    assert (float(fe3[0].split()[2]), float(fe3[-1].split()[2])) == pytest.approx((1e-11, 1e-13), rel=1e-12, abs=0)
    output = capsys.readouterr().out
    assert (
        "WARNING: fe_3.trparams gives rates from 1.0000e+02 K to 1.0000e+06 K only. recombrates.txt has no rates"
        " for Z=26 Fe ion stage 3 at 40 temperatures of the grid. The block has rows from 10^2.0 K to 10^6.0 K."
        " ARTIS stops for this ion if RECOMBCALIBRATION_T_ELEC is outside that range." in output
    )


def test_makerecombratefile_stops_for_a_bad_trparams_file(tmp_path, monkeypatch):
    """A bad .trparams file stops the run, and the recombrates.txt of the earlier run stays."""
    xuvtop = tmp_path / "dbase"
    write_trparams(xuvtop, "fe_2", trparams_test_rows, count=3)
    monkeypatch.setenv("XUVTOP", str(xuvtop))
    ch = fake_chianti(rrparams={"fe_2": {"rrtype": 1}}, drparams={"fe_2": {"drtype": 1}})
    outputfolder = tmp_path / "artis_files"
    outputfolder.mkdir()
    (outputfolder / "recombrates.txt").write_text("the rates of an earlier run\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not have 3 rows"):
        run_makerecombratefile(tmp_path, monkeypatch, ch, uppermost_ion_stage=2)
    assert [path.name for path in outputfolder.iterdir()] == ["recombrates.txt"]
    assert (outputfolder / "recombrates.txt").read_text(encoding="utf-8") == "the rates of an earlier run\n"


def test_makerecombratefile_stops_for_a_trparams_table_between_two_grid_points(tmp_path, monkeypatch, capsys):
    """A table that covers no temperature of the grid stops the run, because ARTIS stops for a block with no row."""
    xuvtop = tmp_path / "dbase"
    write_trparams(xuvtop, "fe_2", [(1.1e4, 4e-12), (1.2e4, 3e-12)])
    monkeypatch.setenv("XUVTOP", str(xuvtop))
    with pytest.raises(
        ValueError,
        match=r"gives rates from 1\.1000e\+04 K to 1\.2000e\+04 K only, and no temperature of the grid is in that range",
    ):
        run_makerecombratefile(tmp_path, monkeypatch, None, uppermost_ion_stage=2)
    assert not (tmp_path / "artis_files" / "recombrates.txt").exists()
    assert "WARNING" not in capsys.readouterr().out


def test_find_nahar_file_skips_a_sync_copy(tmp_path, capsys):
    """A copy such as "fe2.rrc (1).txt" sorts before each other file, and the function skips it."""
    from artisatomic.makerecombratefile import find_nahar_file

    for name in ("fe2.rrc (1).txt", "fe2.rrc.txt", "fe2.rrc.ls.txt", "fe21.rrc.txt"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert find_nahar_file(tmp_path, 26, 2) == tmp_path / "fe2.rrc.ls.txt"
    output = capsys.readouterr().out
    assert "skipped the file fe2.rrc (1).txt" in output
    assert "2 files have the name fe2.rrc*.txt. The program uses fe2.rrc.ls.txt and not fe2.rrc.txt." in output
    assert find_nahar_file(tmp_path, 26, 3) is None
    assert find_nahar_file(tmp_path, 26, 21) == tmp_path / "fe21.rrc.txt"
    assert not capsys.readouterr().out


def write_photo_input(folder: Path, ntargets: int) -> None:
    """Write a photo_input file of QUB. Each target state has 2S + 1 = 4, L = 3, 2J = 9 and even parity."""
    targetlines = [f"{index:3d}    4    3   9   0" for index in range(1, ntargets + 1)]
    (folder / "photo_input").write_text(
        "\n".join([f"{ntargets} 15 200 ! counts", *targetlines]) + "\n", encoding="utf-8"
    )


def write_qub_co2_phixs_files(folder: Path, level3scale: float) -> None:
    """Write the QUB Co II cross section files 1.gz to 8.gz. The 40 target columns of level 3 have the given scale."""
    import gzip

    energies = np.linspace(0.6, 3.0, 200)
    for levelnumber in range(1, 9):
        scale = level3scale if levelnumber == 3 else 1.0
        rows = (" ".join(f"{value:.6e}" for value in [energy, *[scale / energy] * 40]) for energy in energies)
        with gzip.open(folder / f"{levelnumber}.gz", "wt", encoding="utf-8") as fout:
            fout.write("\n".join(rows) + "\n")
    write_photo_input(folder, 40)


def test_qub_co2_level_with_no_positive_cross_section_gets_no_table(tmp_path, monkeypatch):
    """A Co II level with zeros in each of its 40 target columns gets a warning and no table, and the run continues."""
    from artisatomic.base import IonLog

    datapath = tmp_path / "otherdisk"
    datapath.mkdir()
    write_qub_co2_phixs_files(datapath, level3scale=0.0)
    # a link below the data folder, so the test also checks that the log keeps the path of the link
    adasfolder = tmp_path / "atomic-data-adas"
    adasfolder.mkdir()
    (adasfolder / "co_tyndall").symlink_to(datapath)
    monkeypatch.setattr(readadasdata, "adasfolder", adasfolder)
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", adasfolder.resolve() / "co_tyndall")

    args = build_parser().parse_args([])
    crosssections = np.zeros((8, args.nphixspoints))
    targetfractions: list[list[tuple[int, float]]] = [[] for _ in range(8)]
    stream = io.StringIO()
    flog = IonLog(stream)
    channels = readadasdata.read_co2_phixs_channels(27, 2, args, flog)
    assert channels.reducedtables[2] == {}
    assert all(len(channels.reducedtables[levelid]) == 40 for levelid in range(8) if levelid != 2)
    assert (
        "Level 3 has no positive cross section to the target channel 1. (the first of 40 such lines in the log file)"
    ) in flog.comments["phixsdata"]
    assert "The cross sections of level 3 come from atomic-data-adas/co_tyndall/3." in stream.getvalue()

    # Each target channel of the test files has its threshold at one energy, with the J and the parity
    # of the two upper levels. Each upper level gets one target channel, so 38 target channels have no level.
    dfupperlevels = pl.DataFrame(
        {
            "levelname": ["3d7_a4Fe[9/2]", "3d6(5D)4s_b4Fe[9/2]"],
            "energyabovegsinpercm": [0.0, 5.0],
            "j": [4.5, 4.5],
        }
    )
    resolve_phixs_channels(channels, dfupperlevels, crosssections, targetfractions, flog)
    assert targetfractions[2] == []
    assert all([target for target, _ in targetfractions[levelid]] == [0, 1] for levelid in range(8) if levelid != 2)
    assert any("level 3 has a zero cross section to each target" in line for line in flog.comments["phixsdata"])
    assert any(
        line.startswith("WARNING: The upper ion has no level for 38 target channels with a cross section.")
        for line in flog.comments["phixsdata"]
    )
    # the comment block names the first such target channel, and the log file names each one
    assert (
        "The target channel 3 has no level of the upper ion. It has 2S + 1 = 4, L = 3, 2J = 9 and the parity 0."
        " (the first of 38 such lines in the log file)"
    ) in flog.comments["phixsdata"]
    assert all(
        f"The target channel {number} has no level of the upper ion." in stream.getvalue() for number in range(3, 41)
    )
    assert any(
        line.startswith(
            "The target channels with no level of the upper ion hold 95.00% of the reduced cross section of level 1."
        )
        for line in flog.comments["phixsdata"]
    )
    # the two targets of a level have one shape and one threshold, so each gets one half
    assert all(
        [fraction for _, fraction in targetfractions[levelid]] == pytest.approx([0.5, 0.5])
        for levelid in range(8)
        if levelid != 2
    )
    assert (
        "The targets of this ion have a different rule from the file comment. A level has one table, with the shape"
        " of the sum of the reduced tables of its targets. The fraction of a target times that table keeps the"
        " recombination rate from the target, at the temperature T of the file comment. The target cut removes a"
        " target by its fraction, and not by the sum of its reduced table."
    ) in flog.comments["phixsdata"]


@pytest.mark.parametrize("overrides", phixs_option_sets)
def test_qub_co2_targets_keep_their_recombination_integrals(tmp_path, monkeypatch, overrides):
    """Each target of a Co II level keeps the recombination integral of its column, where the columns have different shapes.

    The first target column has a peak at its threshold. The second column opens 0.05 Ryd higher
    and is broad, and the plain sums give it most of the cross section. The third column is weak,
    so the cut removes its target. The fourth column is closed. The reader must give each option
    of the run to the merge.
    """
    import gzip

    energies = np.linspace(0.6, 3.0, 2001)
    peak = 5.0 * np.exp(-(energies - 0.6) / 0.03) + 0.1
    broad = np.where(energies < 0.65, 0.0, 0.2 + 2.0 * (1.0 - np.exp(-(energies - 0.65) / 0.3)))
    weak = 0.004 * (0.6 / energies) ** 3
    rows = [
        " ".join(f"{value:.6e}" for value in (energy, a, b, c, 0.0))
        for energy, a, b, c in zip(energies, peak, broad, weak, strict=True)
    ]
    for levelnumber in range(1, 9):
        with gzip.open(tmp_path / f"{levelnumber}.gz", "wt", encoding="utf-8") as fout:
            fout.write("\n".join(rows) + "\n")
    write_photo_input(tmp_path, 4)
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)

    # the values that the reader reads from the files
    printed = np.array([[float(field) for field in row.split()] for row in rows])
    tables = [printed[printed[:, column] > 0.0][:, [0, column]] for column in (1, 2, 3)]
    thresholds = [float(table[0, 0]) for table in tables]
    assert thresholds == pytest.approx([0.6, 0.65, 0.6], abs=2e-3)
    # The energy of a target channel is its threshold above the lowest threshold. The first and the
    # third target channel have one threshold, so the third level is near the first level. Target
    # channel n then goes to the upper level n.
    dfupperlevels = pl.DataFrame(
        {
            "levelname": ["3d7_a4Fe[9/2]", "3d6(5D)4s_b4Fe[9/2]", "3d6(3F)4s_c4Fe[9/2]"],
            "energyabovegsinpercm": [0.0, (thresholds[1] - thresholds[0]) * ryd_to_ev / hc_in_ev_cm, 5.0],
            "j": [4.5, 4.5, 4.5],
        }
    )

    args = phixs_args(**overrides)
    crosssections = np.zeros((8, args.nphixspoints))
    targetfractions: list[list[tuple[int, float]]] = [[] for _ in range(8)]
    flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        channels = readadasdata.read_co2_phixs_channels(27, 2, args, flog)
        resolve_phixs_channels(channels, dfupperlevels, crosssections, targetfractions, flog)
    assert (channels.optimaltemperature, channels.phixsnuincrement, channels.interpolation) == (
        args.optimaltemperature,
        args.phixsnuincrement,
        args.phixsinterpolation,
    )

    # the reduced table of each column
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    reduced = [
        reduce_phixs_tables_worker(args.optimaltemperature, xgrid, table, interpolation=args.phixsinterpolation)
        for table in tables
    ]
    assert reduced[1].sum() > 2.0 * reduced[0].sum()

    kept, expected_fractions, expected_table, expected_dropped = expected_route_merge(reduced, thresholds, args)
    assert kept == [0, 1]
    assert list(expected_dropped) == [2]
    for levelid in range(8):
        assert [target for target, _ in targetfractions[levelid]] == [0, 1]
        fractions = [fraction for _, fraction in targetfractions[levelid]]
        assert fractions == pytest.approx(expected_fractions)
        np.testing.assert_allclose(crosssections[levelid], expected_table)
        for fraction, table, threshold in zip(fractions, reduced, thresholds, strict=False):
            assert artis_recombination_integral(fraction * crosssections[levelid], threshold, args) == pytest.approx(
                artis_recombination_integral(table, threshold, args)
            )
    # the target with the peak at its threshold has more than two times its share of the plain sums
    assert targetfractions[0][0][1] > 2.0 * reduced[0].sum() / (reduced[0].sum() + reduced[1].sum())
    # the comment block gives the fraction that the dropped target had
    assert (
        f"The output drops the upper level 3 as a target of level 1. Its fraction before the cut is"
        f" {expected_dropped[2]:.2%}, which is at most 2%. Another target has a larger fraction."
        " (the first of 8 such lines in the log file)"
    ) in flog.comments["phixsdata"]
    assert 0.0005 < expected_dropped[2] <= PHIXS_TARGET_FRACTION_CUT


def read_co2_sample_channels(monkeypatch) -> tuple[PhixsChannels, pl.DataFrame]:
    """Read the target channels of the committed QUB Co II sample, and the QUB levels of Co III."""
    samplepath = adf04_sample_path().parent
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", samplepath)
    with contextlib.redirect_stdout(io.StringIO()):
        channels = readadasdata.read_co2_phixs_channels(27, 2, phixs_args(), IonLog(io.StringIO()))
        _, energylevels, _, _ = readadasdata.read_adf04(adf04_sample_path(), io.StringIO(), 6000.0, 27, 3)
    return channels, leveltuples_to_pldataframe(energylevels)


def test_qub_co2_sample_holds_the_40_target_channels(monkeypatch):
    """The reader takes each of the 40 target columns, and the first four hold less than half of the cross section.

    In the ground level file, the last 36 columns hold 57.9% of the sum at 2.222 Ryd and 60.5% at
    3.222 Ryd.
    """
    channels, dfco3levels = read_co2_sample_channels(monkeypatch)
    assert len(channels.quantumnumbers) == 40
    # 4F J = 9/2 even, and the last target is 4G J = 11/2 even
    assert (channels.quantumnumbers[0], channels.quantumnumbers[39]) == ((4, 3, 9, 0), (4, 4, 11, 0))
    assert all(len(channels.reducedtables[levelid]) == 40 for levelid in range(8))

    # the sums of the source file, before a downsample and before a cut
    with xopen(adf04_sample_path().parent / "1.gz", "rt", encoding="utf-8") as fin:
        rows = np.array([[float(field) for field in line.split()] for line in fin])
    assert rows.shape[1] == 41
    for energy_ryd, othershare in ((2.22178, 0.57905), (3.22177, 0.605154)):
        row = rows[np.argmin(np.abs(rows[:, 0] - energy_ryd))]
        assert row[5:].sum() / row[1:].sum() == pytest.approx(othershare, abs=1e-5)
    # the sample holds the first row of each channel with a cross section, which is its threshold
    assert rows[0, 0] == channels.thresholds_ryd[0][0]
    assert all(rows[0, column] == 0.0 for column in range(2, 41))

    # The threshold of a channel above the threshold of the first channel is the energy of its target.
    # The rows of the source are 1e-5 Ryd (1.1 cm^-1) apart.
    levelenergies = dfco3levels["energyabovegsinpercm"].to_list()
    for channel in range(40):
        excitation_percm = (
            (channels.thresholds_ryd[0][channel] - channels.thresholds_ryd[0][0]) * ryd_to_ev / hc_in_ev_cm
        )
        assert excitation_percm == pytest.approx(levelenergies[channel], abs=1.2)

    reducedsums = [float(channels.reducedtables[0][channel].sum()) for channel in range(40)]
    assert sum(reducedsums[:4]) / sum(reducedsums) == pytest.approx(0.452, abs=1e-3)


def test_qub_co2_channels_go_to_the_co3_levels_and_the_cut_comes_after(monkeypatch):
    """Each channel goes to its level of Co III, and the 2% cut then applies to the 40 targets of a level.

    Each target that stays keeps the recombination integral of its channel, at the threshold of
    that channel.
    """
    channels, dfco3levels = read_co2_sample_channels(monkeypatch)
    matches = match_channels_to_levels(channels, dfco3levels)
    # the levels of Co III come from the same calculation, so channel n is the level with the file index n
    assert {channel: match.levelid for channel, match in matches.items()} == {channel: channel for channel in range(40)}
    assert max(abs(match.energydifference_percm) for match in matches.values()) < 1.2
    # photo_input gives L = 2 for the target 29, and the level at its energy is 3p63d64s(4P) J = 5/2
    assert [channel for channel, match in matches.items() if match.sameterm is False] == [28]
    assert dfco3levels["levelname"][28] == "3p63d64s(4P)_4Pe[5/2]_id=29"

    args = phixs_args()
    crosssections = np.zeros((dfco3levels.height, args.nphixspoints))
    targetfractions: list[list[tuple[int, float]]] = [[] for _ in range(dfco3levels.height)]
    flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_phixs_channels(channels, dfco3levels, crosssections, targetfractions, flog)

    # the target level ids and the fractions of the ground level of Co II
    assert [target for target, _ in targetfractions[0]] == [0, 1, 2, 4, 5, 6, 7, 9, 11, 12]
    assert [fraction for _, fraction in targetfractions[0]] == pytest.approx(
        [0.3018, 0.1067, 0.0336, 0.1116, 0.0328, 0.0263, 0.1485, 0.0240, 0.1621, 0.0526], abs=1e-4
    )
    # The plain sums of the reduced tables give the targets 5 and 6 less than 2% of the 40 channels.
    groundsums = [float(channels.reducedtables[0][channel].sum()) for channel in range(40)]
    assert all(groundsums[channel] / sum(groundsums) < PHIXS_TARGET_FRACTION_CUT for channel in (5, 6))
    # the level 3d7(4F)4s a5F J = 5 goes mainly to the levels of 3d6 4s, which the first four columns do not hold
    assert [target for target, _ in targetfractions[3]] == [0, 1, 17, 18, 19, 22, 28, 29, 30, 35, 36, 39]
    for levelid in range(8):
        reduced = channels.reducedtables[levelid]
        thresholds = channels.thresholds_ryd[levelid]
        kept = [target for target, _ in targetfractions[levelid]]
        fractions = [fraction for _, fraction in targetfractions[levelid]]
        assert sum(fractions) == pytest.approx(1.0)
        # the cut: each target that stays has a fraction above 2%
        assert min(fractions) > PHIXS_TARGET_FRACTION_CUT
        # channel n goes to the upper level n, so the expected result has the target level ids
        expected_kept, expected_fractions, expected_table, _ = expected_route_merge(
            [reduced[channel] for channel in range(40)], [thresholds[channel] for channel in range(40)], args
        )
        assert kept == expected_kept
        assert fractions == pytest.approx(expected_fractions)
        np.testing.assert_allclose(crosssections[levelid], expected_table)
        # each target that stays keeps the recombination integral of its channel
        for target, fraction in targetfractions[levelid]:
            assert artis_recombination_integral(
                fraction * crosssections[levelid], thresholds[target], args
            ) == pytest.approx(artis_recombination_integral(reduced[target], thresholds[target], args))
    assert not crosssections[8:].any()
    assert targetfractions[8:] == [[] for _ in range(dfco3levels.height - 8)]
    comments = "\n".join(flog.comments["phixsdata"])
    assert "40 of the 40 target channels match a level of the upper ion." in comments
    assert (
        "The source gives 2S + 1 = 4 and L = 2 for the target channel 29. The level at its energy, with its J and its"
        " parity, is the upper level 29, 3p63d64s(4P)_4Pe[5/2]_id=29. The run takes that level as the target."
    ) in comments
    assert (
        "Level 1 keeps 10 of 40 targets, with 94.68% of the reduced cross section of its matched target channels."
        in comments
    )
    # each match of the sample is a match by the energy
    assert all(match.byenergy for match in matches.values())
    assert "matched by the term" not in comments


def test_match_channels_to_levels_of_another_data_set():
    """With levels of another data set, a channel goes to the nearest level of its term, and a channel can have no level."""
    table = np.ones(3)
    # the thresholds of one lower level: the targets are at 0, 15200, 55700 and 90000 cm^-1
    excitations_percm = [0.0, 15200.0, 55700.0, 90000.0]
    thresholds = {channel: 1.2 + energy * hc_in_ev_cm / ryd_to_ev for channel, energy in enumerate(excitations_percm)}
    channels = make_phixs_channels(
        [(4, 3, 9, 0), (4, 1, 5, 0), (4, 2, 7, 0), (2, 5, 11, 0)],
        {0: dict.fromkeys(range(4), table), 1: {0: table}},
        {0: thresholds, 1: {0: 1.3}},
    )
    # CMFGEN names, with the 4D level before the 4P level, and energies that differ by a calculation error.
    # 3d7_b4Pe[5/2] has the term of the second channel, and it is too far from that channel.
    dfupperlevels = pl.DataFrame(
        {
            "levelname": ["3d7_a4Fe[9/2]", "3d6(5D)4s_a4De[7/2]", "3d7_a4Pe[5/2]", "3d7_b4Pe[5/2]", "3d7_a4Do[7/2]"],
            "energyabovegsinpercm": [0.0, 54000.0, 16000.0, 70000.0, 55700.0],
            "j": [4.5, 3.5, 2.5, 2.5, 3.5],
        }
    )
    matches = match_channels_to_levels(channels, dfupperlevels)
    # the odd level at the exact energy of the third channel has the wrong parity. The fourth channel has no level.
    assert {channel: match.levelid for channel, match in matches.items()} == {0: 0, 1: 2, 2: 1}
    assert matches[1].energydifference_percm == pytest.approx(800.0)
    assert all(match.sameterm for match in matches.values())
    # the first target channel matches by the energy, and the other two by the term
    assert [match.byenergy for _, match in sorted(matches.items())] == [True, False, False]

    crosssections = np.zeros((2, 3))
    targetfractions: list[list[tuple[int, float]]] = [[], []]
    flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_phixs_channels(channels, dfupperlevels, crosssections, targetfractions, flog)
    assert targetfractions == [
        [(0, pytest.approx(1 / 3)), (2, pytest.approx(1 / 3)), (1, pytest.approx(1 / 3))],
        [(0, 1.0)],
    ]
    assert crosssections.tolist() == [[3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]
    comments = "\n".join(flog.comments["phixsdata"])
    assert "3 of the 4 target channels match a level of the upper ion." in comments
    assert (
        "WARNING: The upper ion has no level for 1 target channel with a cross section. The output does not have the"
        " cross section of each such target channel.\n" in comments
    )
    assert (
        "The target channel 4 has no level of the upper ion. It has 2S + 1 = 2, L = 5, 2J = 11 and the parity 0.\n"
        in comments
    )
    assert (
        "The target channels with no level of the upper ion hold 25.00% of the reduced cross section of level 1."
        in comments
    )
    # the comment block gives the energy offset of a match by the term
    assert (
        "The target channel 2 goes to the upper level 3, 3d7_a4Pe[5/2], which has the term, J and parity of the target"
        " channel. The level is +800.0 cm^-1 from the target channel. (the first of 2 such lines in the log file)"
    ) in flog.comments["phixsdata"]


def test_match_channels_keeps_each_valid_match_of_a_term():
    """Two channels of one term keep a level each, where the nearest level of the first channel is the only level of the second.

    The channels are at 1000 and 4000 cm^-1, and the levels at 0 and 1100 cm^-1. A match of each
    channel to its nearest free level gives the level at 1100 cm^-1 to the first channel. The
    second channel then has no level within 3000 cm^-1.
    """
    from artisatomic.phixs import match_in_energy_order

    assert match_in_energy_order([1000.0, 4000.0], [0.0, 1100.0], 3000.0) == [0, 1]
    # with a free choice, a channel takes its nearest level, and a level too far away stays free
    assert match_in_energy_order([1000.0, 4000.0], [0.0, 1100.0, 4100.0], 3000.0) == [1, 2]
    assert match_in_energy_order([1000.0], [5000.0], 3000.0) == [None]
    assert match_in_energy_order([], [1.0], 3000.0) == []
    assert match_in_energy_order([100.0, 200.0, 9000.0], [150.0], 3000.0) in ([0, None, None], [None, 0, None])

    table = np.ones(3)
    # the ground channel, and the two channels of one term, J and parity
    thresholds = {
        channel: 1.0 + energy * hc_in_ev_cm / ryd_to_ev for channel, energy in enumerate([0.0, 1000.0, 4000.0])
    }
    channels = make_phixs_channels(
        [(4, 3, 9, 0), (2, 2, 5, 0), (2, 2, 5, 0)], {0: dict.fromkeys(range(3), table)}, {0: thresholds}
    )
    dfupperlevels = pl.DataFrame(
        {
            "levelname": ["3d7_a4Fe[9/2]", "3d7_a2De[5/2]", "3d7_b2De[5/2]"],
            "energyabovegsinpercm": [0.0, 20.0, 1100.0],
            "j": [4.5, 2.5, 2.5],
        }
    )
    matches = match_channels_to_levels(channels, dfupperlevels)
    assert {channel: match.levelid for channel, match in matches.items()} == {0: 0, 1: 1, 2: 2}


def test_channel_excitation_energies_use_each_lower_level():
    """A channel that the lower level with the most channels does not have gets its energy through a shared channel."""
    from artisatomic.phixs import channel_excitation_energies

    table = np.ones(3)
    percm = hc_in_ev_cm / ryd_to_ev
    channels = make_phixs_channels(
        [(4, 3, 9, 0)] * 5,
        {0: {0: table, 1: table}, 1: {0: table, 2: table}, 2: {3: table, 4: table}},
        {
            # the second level is 0.2 Ryd above the first level, so each of its thresholds is 0.2 Ryd lower
            0: {0: 1.0, 1: 1.0 + 1500.0 * percm},
            1: {0: 0.8, 2: 0.8 + 4000.0 * percm},
            # no channel of the third level is a channel of a different level
            2: {3: 0.5, 4: 0.6},
        },
    )
    energies = channel_excitation_energies(channels)
    assert sorted(energies) == [0, 1, 2]
    assert [energies[channel] for channel in (0, 1, 2)] == pytest.approx([0.0, 1500.0, 4000.0], abs=1e-6)
    assert channel_excitation_energies(make_phixs_channels([], {}, {})) == {}


def test_match_channels_to_levels_with_jj_coupled_names():
    """A level with a J and a parity, but with no term in its name, can take the target channel at its energy.

    The jj-coupled names of the JPLT levels give no term, and they give no parity for an odd level.
    The column parity of the frame gives the parity.
    """
    dfupperlevels = pl.DataFrame(
        {
            "levelname": ["1,even,{  3d- 4  3d+ 3 }", "2,odd,{  3d- 4  3d+ 2  4p+ 1 }", "3,even,{  3d- 3  3d+ 4 }"],
            "energyabovegsinpercm": [0.0, 500.0, 1000.0],
            "j": [4.5, 3.5, 3.5],
            "parity": [0, 1, 0],
        }
    )
    assert level_quantum_numbers(dfupperlevels) == [(None, None, 9, 0), (None, None, 7, 1), (None, None, 7, 0)]
    # with no column parity, the odd name gives no parity
    assert level_quantum_numbers(dfupperlevels.drop("parity"))[1] is None

    table = np.ones(3)
    percm = hc_in_ev_cm / ryd_to_ev
    channels = make_phixs_channels(
        [(4, 3, 9, 0), (4, 3, 7, 0)], {0: {0: table, 1: table}}, {0: {0: 1.0, 1: 1.0 + 841.0 * percm}}
    )
    matches = match_channels_to_levels(channels, dfupperlevels)
    # The second target channel is 159 cm^-1 from the level with its J and parity. The second rule
    # needs the term, so that target channel has no level.
    assert {channel: (match.levelid, match.byenergy, match.sameterm) for channel, match in matches.items()} == {
        0: (0, True, None)
    }

    crosssections = np.zeros((1, 3))
    targetfractions: list[list[tuple[int, float]]] = [[]]
    flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_phixs_channels(channels, dfupperlevels, crosssections, targetfractions, flog)
    assert targetfractions == [[(0, 1.0)]]
    comments = "\n".join(flog.comments["phixsdata"])
    assert (
        "The target channel 1 goes to the upper level 1, 1,even,{  3d- 4  3d+ 3 }, at its energy and with its J and"
        " parity. The name of that level gives no term."
    ) in comments
    assert "WARNING: The upper ion has no level for 1 target channel with a cross section." in comments
    assert "1 of the 2 target channels matches a level of the upper ion." in comments
    assert "Level 1 keeps 1 of 1 target, with 100.00% of the reduced cross section" in comments


def test_resolve_phixs_channels_reports_a_level_with_cross_sections_only_to_unmatched_channels():
    """A level whose target channels with a cross section all have no level gets a warning of its own, and no table.

    If no level gets a table, the run stops. The ion would then have no comment block to show the loss.
    """
    table = np.ones(3)
    percm = hc_in_ev_cm / ryd_to_ev
    channels = make_phixs_channels(
        [(4, 3, 9, 0), (2, 5, 11, 0)],
        {0: {0: table, 1: table}, 1: {1: table}},
        {0: {0: 1.0, 1: 1.0 + 20000.0 * percm}, 1: {1: 0.9 + 20000.0 * percm}},
    )
    dfupperlevels = pl.DataFrame({"levelname": ["3d7_a4Fe[9/2]"], "energyabovegsinpercm": [0.0], "j": [4.5]})
    crosssections = np.zeros((2, 3))
    targetfractions: list[list[tuple[int, float]]] = [[], []]
    flog = IonLog(io.StringIO())
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_phixs_channels(channels, dfupperlevels, crosssections, targetfractions, flog)
    assert targetfractions == [[(0, 1.0)], []]
    comments = "\n".join(flog.comments["phixsdata"])
    assert (
        "WARNING: No target channel of level 2 with a cross section has a level of the upper ion, so the level gets no"
        " table." in comments
    )
    assert "zero cross section" not in comments
    assert (
        "The target channels with no level of the upper ion hold 50.00% of the reduced cross section of level 1."
        in (comments)
    )

    # the only level of the upper ion is too far from the first target channel, even for the second rule
    farlevels = dfupperlevels.with_columns(pl.lit(9000.0).alias("energyabovegsinpercm"))
    with (
        contextlib.redirect_stdout(io.StringIO()),
        pytest.raises(ValueError, match="No target channel with a cross section matches a level of the upper ion"),
    ):
        resolve_phixs_channels(channels, farlevels, np.zeros((2, 3)), [[], []], IonLog(io.StringIO()))


def test_qub_co2_negative_cross_section_stops_the_run(tmp_path, monkeypatch):
    """A cross section is never negative, so a negative value in a target column is an error in the file."""
    write_qub_co2_phixs_files(tmp_path, level3scale=-1.0)
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)

    args = build_parser().parse_args([])
    with pytest.raises(
        ValueError, match=r"3\.gz has 8000 negative or non-finite values in the energy column and the 40 target columns"
    ):
        readadasdata.read_co2_phixs_channels(27, 2, args, io.StringIO())


@pytest.mark.parametrize("token", ["nan", "-nan", "NaN", "inf"])
def test_qub_co2_cross_section_that_is_not_finite_stops_the_run(tmp_path, monkeypatch, token):
    """Polars reads "nan" and "inf" as numbers, and a NaN is not below zero. The check must still find it.

    The token is on the threshold row of the first target channel. A mask of the positive values
    would remove that row, and the threshold would then come from the next row.
    """
    import gzip

    write_qub_co2_phixs_files(tmp_path, level3scale=1.0)
    with gzip.open(tmp_path / "1.gz", "rt", encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    fields = lines[0].split()
    fields[1] = token
    lines[0] = " ".join(fields)
    with gzip.open(tmp_path / "1.gz", "wt", encoding="utf-8") as fout:
        fout.write("\n".join(lines) + "\n")
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)
    with pytest.raises(
        ValueError, match=r"1\.gz has 1 negative or non-finite value in the energy column and the 40 target columns"
    ):
        readadasdata.read_co2_phixs_channels(27, 2, phixs_args(), io.StringIO())


@pytest.mark.parametrize("declared", [39, 41])
def test_qub_co2_column_count_must_equal_the_targets_of_photo_input(tmp_path, monkeypatch, declared):
    """The run stops if photo_input declares fewer targets than the files have columns, or more targets.

    With fewer targets, the reader would leave the other columns out. With more targets, some
    targets have no column.
    """
    write_qub_co2_phixs_files(tmp_path, level3scale=1.0)
    write_photo_input(tmp_path, declared)
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)
    with pytest.raises(
        ValueError, match=rf"1\.gz has 40 target columns, and photo_input declares {declared} target states"
    ):
        readadasdata.read_co2_phixs_channels(27, 2, phixs_args(), io.StringIO())


def test_qub_co2_read_error_comes_after_the_log_line_of_its_file(tmp_path, monkeypatch):
    """The error names the bad file, and the log line that names the file comes directly before it.

    A missing later file must not hide the error of an earlier file.
    """
    import gzip

    write_qub_co2_phixs_files(tmp_path, level3scale=1.0)
    with gzip.open(tmp_path / "3.gz", "rt", encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    lines[5] = "abc " + lines[5].split(maxsplit=1)[1]
    with gzip.open(tmp_path / "3.gz", "wt", encoding="utf-8") as fout:
        fout.write("\n".join(lines) + "\n")
    (tmp_path / "5.gz").unlink()
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)

    args = phixs_args()
    flog = io.StringIO()
    with pytest.raises(
        ValueError,
        match=r"artisatomic cannot read the energy and the 40 target columns of .*3\.gz: conversion from `str` to `f64`"
        r" failed",
    ):
        readadasdata.read_co2_phixs_channels(27, 2, args, flog)
    assert "The cross sections of level 3 come from" in flog.getvalue().splitlines()[-1]


def test_read_adas_co3_names_the_file_and_the_line_of_a_bad_radiative_row(tmp_path, monkeypatch):
    """A short row of adf04rad_v1 stops the run, and the message names the file and the line."""
    import shutil

    sample = adf04_sample_path().parent
    shutil.copy(find_file_check_extension_or_raise(sample / "adf04_v1"), tmp_path)
    with xopen_check_extension(sample / "adf04rad_v1") as fin:
        lines = fin.read().splitlines()
    monkeypatch.setattr(readadasdata, "tyndall_co3_path", tmp_path)
    args = argparse.Namespace(electrontemperature=5000.0)

    (tmp_path / "adf04rad_v1").write_text("\n".join([*lines, "4 1"]) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=rf"Line {len(lines) + 1} of .*adf04rad_v1 does not hold two file indices and an A-value: '4 1'$",
    ):
        readadasdata.read_adas_levels_and_transitions(27, 3, io.StringIO(), args)

    # int() reads the index, but the frame of the file indices has 64-bit integers
    (tmp_path / "adf04rad_v1").write_text(
        "\n".join([*lines, "99999999999999999999 1 1.0E+08"]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"adf04rad_v1 has a file index that is too large for a 64-bit integer"):
        readadasdata.read_adas_levels_and_transitions(27, 3, io.StringIO(), args)


# Two components of the Li I 670.8 nm line (2s 2S1/2 - 2p 2P3/2, isotope 7) and one whole line
# (2s 2S1/2 - 3p 2P3/2) from gf0300.all. The energies of a component carry its hyperfine shift.
li_gfall_lines = [
    (
        "   670.7749  0.002  3.00      -0.034  0.5 2s  2S       14903.983  1.5 2p  2P      7.56 -5.78 -7.72NBS  0 0  "
        "7-0.806  7-0.034    0    0F1-2          0    0"
    ),
    (
        "   670.7773  0.002  3.00       0.020  0.5 2s  2S       14903.983  1.5 2p  2P      7.56 -5.78 -7.72NBS  0 0  "
        "7-0.359  7-0.034    0    0F2-3          0    0"
    ),
    (
        "   323.2631 -2.253  3.00       0.000  0.5 2s  2S       30925.633  1.5 3p  2P      6.66 -4.50  0.00LN   0 0  "
        "0 0.000  0 0.000    0    0              0    0"
    ),
]


def test_readkuruczdata_combines_isotope_and_hyperfine_components(tmp_path, monkeypatch):
    """The components of a line become one line, with the sum of their gf fractions and no sublevel."""
    from artisatomic.base import IonLog

    flog = IonLog(io.StringIO())
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, li_gfall_lines, flog=flog)

    # the ground level takes its energy from the whole line, and not from the shifted components
    assert dflevels["energyabovegsinpercm"].to_list() == [0.0, 14903.983, 30925.633]
    gf = 10**0.002 * (10**-0.806 + 10**-0.359) * 10**-0.034
    expected_a = gf / (gf_to_a_coefficient * 4 * (1e8 / 14903.983) ** 2)
    row = dftransitions.filter(pl.col("upperlevel") == 1)
    assert row.height == 1
    assert row["A"].item() == pytest.approx(expected_a, rel=1e-12)
    assert any("combined 2 isotope and hyperfine components into 1 lines" in line for line in flog.comments["adata"])


def read_gfall_lines(
    tmp_path, monkeypatch, lines: list[str], *, atomic_number: int = 3, ion_stage: int = 1, flog: t.Any = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read gfall lines as the Kurucz file of an ion (Li I by default). Give the levels and the transitions."""
    (tmp_path / "zztar").mkdir(exist_ok=True)
    filename = f"gf{atomic_number:02d}{ion_stage - 1:02d}.all"
    (tmp_path / "zztar" / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", tmp_path)
    _, dflevels, dftransitions = readkuruczdata.read_levels_and_transitions(
        atomic_number, ion_stage, io.StringIO() if flog is None else flog
    )
    return dflevels, dftransitions


# These rows come from zztar/gf0801.all (O II). The first two start at the odd ground level, and the
# third is a permitted line of 2p3 2D. The last four are the lines between the odd levels 2p3 2D and
# 2p3 2P. "5s'  2D" has a prime, so the label gives no parity. "5d   2D" gives an even parity.
oii_permitted_rows = [
    "    35.9531 -6.760  8.01       0.000  1.5 2p3 *4S     278140.000  2.5 5s'  2D     0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
    "    37.6143 -1.430  8.01       0.000  1.5 2p3 *4S     265856.000  2.5 5d   2D     0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
    "    39.7884 -1.610  8.01   26810.700  2.5 2p3 *2D     278140.000  2.5 5s'  2D     0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
]
oii_forbidden_rows = [
    "   731.9860 -9.009  8.01   26810.700  2.5 2p3 *2D      40468.400  0.5 2p3 *2P    -0.79  0.00  0.00NBS  0 0  0 0.000  0 0.000    0    0              0    0",
    "   732.0664 -8.432  8.01   26810.700  2.5 2p3 *2D      40466.900  1.5 2p3 *2P    -0.75  0.00  0.00NBS  0 0  0 0.000  0 0.000    0    0              0    0",
    "   733.0488 -8.792  8.01   26830.500  1.5 2p3 *2D      40468.400  0.5 2p3 *2P    -0.79  0.00  0.00NBS  0 0  0 0.000  0 0.000    0    0              0    0",
    "   733.1294 -8.706  8.01   26830.500  1.5 2p3 *2D      40466.900  1.5 2p3 *2P    -0.75  0.00  0.00NBS  0 0  0 0.000  0 0.000    0    0              0    0",
]


def oii_forbidden_flags(
    tmp_path, monkeypatch, rows: list[str]
) -> tuple[dict[tuple[float, float], tuple[bool, float]], pl.DataFrame, str]:
    """Read O II rows. Give the forbidden flag and coll_str of each line between 2p3 2D and 2p3 2P.

    The key of a line is the energy of its lower level and of its upper level. The function also
    gives the levels and the comment lines of transitiondata.txt.
    """
    from artisatomic.base import IonLog
    from artisatomic.output import resolve_coll_str

    flog = IonLog(io.StringIO())
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, rows, atomic_number=8, ion_stage=2, flog=flog)
    energyof = dict(zip(dflevels["levelid"].to_list(), dflevels["energyabovegsinpercm"].to_list(), strict=True))
    # the writer joins the collision strengths, and O II of Kurucz has none
    resolved = resolve_coll_str(
        add_level_ids_forbidden(dflevels, dftransitions).with_columns(upsilon=pl.lit(None, dtype=pl.Float64))
    )
    flags = {
        (energyof[lower], energyof[upper]): (forbidden, coll_str)
        for lower, upper, forbidden, coll_str in resolved.select(
            "lowerlevel", "upperlevel", "forbidden", "coll_str"
        ).iter_rows()
    }
    doublet = {key: value for key, value in flags.items() if key[0] in {26810.7, 26830.5} and key[1] < 50000.0}
    assert len(doublet) == 4
    assert all(value == (False, -1.0) for key, value in flags.items() if key not in doublet)
    return doublet, dflevels, "\n".join(flog.comments["transitiondata"])


def test_readkuruczdata_keeps_the_parity_of_the_o2_levels(tmp_path, monkeypatch):
    """The four O II lines between the odd levels 2p3 2D and 2p3 2P are forbidden, with coll_str = -2.

    The "*" marks give an odd parity to the four levels, so the parities make each line forbidden.
    With null parities, only the line from J = 5/2 to J = 1/2 is forbidden, because it breaks the
    delta J rule.
    """
    doublet, dflevels, comments = oii_forbidden_flags(tmp_path, monkeypatch, oii_permitted_rows + oii_forbidden_rows)
    assert doublet == {
        (26810.7, 40468.4): (True, -2.0),
        (26810.7, 40466.9): (True, -2.0),
        (26830.5, 40468.4): (True, -2.0),
        (26830.5, 40466.9): (True, -2.0),
    }
    parityof = dict(zip(dflevels["energyabovegsinpercm"].to_list(), dflevels["parity"].to_list(), strict=True))
    assert parityof == {
        0.0: 1,
        26810.7: 1,
        26830.5: 1,
        40466.9: 1,
        40468.4: 1,
        265856.0: 0,
        278140.0: None,
    }
    assert "The labels give a parity to 6 of 7 levels." in comments


def test_readkuruczdata_gives_no_parity_to_a_level_with_conflicting_labels(tmp_path, monkeypatch):
    """A level with an odd label and an even label has no clear parity, so the parity makes none of its lines forbidden."""
    # the level at 40468.4 cm^-1 with a second spelling, on a line from the ground level
    conflict = (
        oii_forbidden_rows[0].replace("26810.700  2.5 2p3 *2D", "    0.000  1.5 2p3 *4S").replace("2p3 *2P", "s2p4 2P")
    )
    assert len(conflict) == len(oii_forbidden_rows[0])
    assert conflict != oii_forbidden_rows[0]
    doublet, dflevels, _ = oii_forbidden_flags(
        tmp_path, monkeypatch, [*oii_permitted_rows, conflict, *oii_forbidden_rows]
    )
    assert dflevels.height == 7
    assert dflevels.filter(energyabovegsinpercm=40468.4)["parity"].to_list() == [None]
    assert dflevels.filter(energyabovegsinpercm=40466.9)["parity"].to_list() == [1]
    # the line from J = 5/2 to J = 1/2 breaks the delta J rule, so it is forbidden with no parity also
    assert doublet == {
        (26810.7, 40468.4): (True, -2.0),
        (26810.7, 40466.9): (True, -2.0),
        (26830.5, 40468.4): (False, -1.0),
        (26830.5, 40466.9): (True, -2.0),
    }


def test_kurucz_level_parities_read_the_mark_in_the_term_only():
    """The reader reads the odd-parity mark in the term of a label only.

    A file with no "*" in a term is thus a file with no mark, and it keeps an odd parity from the orbitals.
    """

    def parities(labels: list[str]) -> list[int | None]:
        count = len(labels)
        dfgfall = pl.DataFrame(
            {
                "energyabovegsinpercm_lower": [0.0] * count,
                "j_lower": [0.0] * count,
                "labelkey_lower": [""] * count,
                "label_lower": ["5s2 1S"] * count,
                "energyabovegsinpercm_upper": [1000.0 * (index + 1) for index in range(count)],
                "j_upper": [1.0] * count,
                "labelkey_upper": [""] * count,
                "label_upper": labels,
            }
        )
        return readkuruczdata.level_parities(dfgfall).sort("energyabovegsinpercm")["parity"].to_list()[1:]

    # "s5p 3P" is 5s 5p, which is odd by its orbitals
    assert readkuruczdata.kurucz_label_parity("s5p 3P") == 1
    # no label has a mark in its term: the "*" of the Y II label is outside its term
    assert parities(["s5p 3P", "*(2P)3D 93"])[0] == 1
    # a mark in the term of one label: an odd parity from the orbitals of a label with no mark has no use
    assert parities(["s5p 3P", "5s6p *3P"]) == [None, 1]


def test_readkuruczdata_removes_a_parity_that_a_strong_line_contradicts(tmp_path, monkeypatch):
    """Two levels of the same label parity lose the parity, if a strong line that obeys the delta J rule joins them.

    The reader takes such a line as an electric dipole line, which changes the parity. gfall has some
    wrong odd-parity marks. For example, Lu II marks the even 6s 7s as "s7s *3S".
    """
    # the upper level of the permitted rows with an odd-parity mark that is wrong
    rows = [row.replace("5s'  2D", "5s  *2D") for row in oii_permitted_rows] + oii_forbidden_rows
    assert rows[:3] != oii_permitted_rows
    doublet, dflevels, comments = oii_forbidden_flags(tmp_path, monkeypatch, rows)
    parityof = dict(zip(dflevels["energyabovegsinpercm"].to_list(), dflevels["parity"].to_list(), strict=True))
    # the line from 26810.7 to 278140 cm^-1 has f = 4.1e-3
    assert (parityof[26810.7], parityof[278140.0]) == (None, None)
    assert (parityof[0.0], parityof[26830.5], parityof[40466.9]) == (1, 1, 1)
    # the line from J = 5/2 to J = 1/2 breaks the delta J rule, so it is forbidden with no parity also
    assert doublet == {
        (26810.7, 40468.4): (True, -2.0),
        (26810.7, 40466.9): (False, -1.0),
        (26830.5, 40468.4): (True, -2.0),
        (26830.5, 40466.9): (True, -2.0),
    }
    assert (
        "The labels give a parity to 7 of 7 levels. The reader removed the parity of 2 of them. It found 1 line"
        " with f above 0.0001 between two levels of the same label parity. The count has only lines that obey the"
        " delta J rule. The reader takes such a line as an electric dipole line, which changes the parity, so it"
        " uses neither label." in comments
    )


# These rows come from zztar/gf8001.all (Hg II), which has no odd-parity mark. The second row is the electric
# quadrupole line from 5d10 6s to 5d9 6s2 at 281.5 nm. gfall gives it a guessed loggf of -3.0, so f = 5.0e-4,
# and A = 1.4e5 s^-1.
hgii_rows = [
    "   194.2313 -0.140 80.01       0.000  0.5 6s  2S       51485.000  0.5 6p  2P      0.00  0.00  0.00MIG  0 0  0 0.000  0 0.000    0    0              0    0",
    "   281.4962 -3.000 80.01       0.000  0.5 6s  2S       35514.000  2.5 6s2 2D      0.00  0.00  0.00GUES 0 0  0 0.000  0 0.000    0    0              0    0",
]


def test_readkuruczdata_keeps_the_parities_on_a_strong_line_that_breaks_the_delta_j_rule(tmp_path, monkeypatch):
    """A strong line from J = 1/2 to J = 5/2 removes no parity, and the two even parities make it forbidden.

    A line with a change of J of 2 is not an electric dipole line, so it says nothing about the two labels.
    """
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, hgii_rows, atomic_number=80, ion_stage=2)
    parityof = dict(zip(dflevels["energyabovegsinpercm"].to_list(), dflevels["parity"].to_list(), strict=True))
    assert parityof == {0.0: 0, 35514.0: 0, 51485.0: 1}
    energyof = dict(zip(dflevels["levelid"].to_list(), dflevels["energyabovegsinpercm"].to_list(), strict=True))
    forbiddenof = {
        energyof[upper]: forbidden
        for upper, forbidden in add_level_ids_forbidden(dflevels, dftransitions)
        .select("upperlevel", "forbidden")
        .iter_rows()
    }
    assert forbiddenof == {35514.0: True, 51485.0: False}


# These rows come from zztar/gf0603.all (C IV). The line from 2s 2S to 3d 2D is an electric quadrupole line
# with A = 6.3e5 s^-1 and f = 1.8e-5.
civ_rows = [
    "   154.8187 -0.423  6.03       0.000  0.5 2s  2S       64591.700  1.5 2p *2P      8.42  0.00  0.00WAR  0 0  0 0.000  0 0.000    0    0              0    0",
    "    30.7806 -4.443  6.03       0.000  0.5 2s  2S      324879.800  1.5 3d  2D     10.24  0.00  0.00WAR  0 0  0 0.000  0 0.000    0    0              0    0",
]
# These rows come from zztar/gf1400.all (Si I), which has no odd-parity mark. "10f 3G" leaves out the 3p
# core, so its orbitals give odd for the even 3p 10f. The line to it has A = 4.2e4 s^-1 and f = 3.5e-4.
sii_rows = [
    "   125.5272 -0.358 14.00       0.000  0.0 3p2 3P       79664.000  1.0 s3p3 3S     9.75 -6.71 -8.10K    199  0 0.000  0 0.000    0    0      3       0    0",
    "   671.9609 -2.500 14.00   50054.800  4.0 p3d  3F      64932.510  5.0 10f  3G     0.00  0.00  0.00GUES9999  0 0.000  0 0.000    0    0              0    0",
]


def test_readkuruczdata_finds_a_strong_line_by_f(tmp_path, monkeypatch):
    """The f of a line, and not its A, decides if the line contradicts the parities of its two labels.

    A is proportional to f divided by the square of the wavelength. A short wavelength thus gives a weak
    line a large A, and a long wavelength gives a strong line a small A.
    """
    from artisatomic.base import min_a_asserts_e1

    def parities_and_flags(
        atomic_number: int, ion_stage: int, rows: list[str]
    ) -> tuple[dict[float, int | None], dict[tuple[float, float], tuple[bool, float]]]:
        dflevels, dftransitions = read_gfall_lines(
            tmp_path, monkeypatch, rows, atomic_number=atomic_number, ion_stage=ion_stage
        )
        parityof = dict(zip(dflevels["energyabovegsinpercm"].to_list(), dflevels["parity"].to_list(), strict=True))
        energyof = dict(zip(dflevels["levelid"].to_list(), dflevels["energyabovegsinpercm"].to_list(), strict=True))
        flags = {
            (energyof[lower], energyof[upper]): (forbidden, a)
            for lower, upper, forbidden, a in add_level_ids_forbidden(dflevels, dftransitions)
            .select("lowerlevel", "upperlevel", "forbidden", "A")
            .iter_rows()
        }
        return parityof, flags

    # the C IV line is weak, so the two even labels keep their parity, and the line is forbidden
    parityof, flags = parities_and_flags(6, 4, civ_rows)
    assert parityof == {0.0: 0, 64591.7: 1, 324879.8: 0}
    forbidden, a = flags[0.0, 324879.8]
    assert forbidden
    assert a > min_a_asserts_e1
    assert not flags[0.0, 64591.7][0]

    # the Si I line is strong, so the two odd labels lose their parity, and the line is permitted
    parityof, flags = parities_and_flags(14, 1, sii_rows)
    assert parityof == {0.0: 0, 50054.8: None, 64932.51: None, 79664.0: 1}
    forbidden, a = flags[50054.8, 64932.51]
    assert not forbidden
    assert a < min_a_asserts_e1


# These rows come from zztar/gf0903.all (F IV). The second row has gf = 4.8e-4, so f = 1.6e-4, and
# gf / (2 J_upper + 1) = 9.6e-5. The third row has gf = 1.4e-4, so f = 4.7e-5.
fiv_rows = [
    "    38.8515 -0.510  9.03       0.000  0.0 2p2  3P     257390.000  1.0 s2p3 *1P    0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
    "    30.0631 -3.320  9.03  257390.000  1.0 s2p3 *1P    590024.000  2.0 p4d  *3P    0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
    "    22.6182 -3.850  9.03  147901.600  1.0 s2p3 *3D    590024.000  2.0 p4d  *3P    0.00  0.00  0.00KP   0 0  0 0.000  0 0.000    0    0              0    0",
]


def test_readkuruczdata_calculates_f_with_the_weight_of_the_lower_level(tmp_path, monkeypatch):
    """The reader divides gf by the statistical weight of the lower level, so only the second F IV row is a strong line.

    The test fixes the formula of f. It makes no statement about the mark of "p4d *3P", which is doubtful.
    """
    dflevels, _ = read_gfall_lines(tmp_path, monkeypatch, fiv_rows, atomic_number=9, ion_stage=4)
    parityof = dict(zip(dflevels["energyabovegsinpercm"].to_list(), dflevels["parity"].to_list(), strict=True))
    # With the weight of the upper level, no row is a strong line. With gf, the third row is a strong line also.
    assert parityof == {0.0: 0, 147901.6: 1, 257390.0: None, 590024.0: None}


# These five rows come from extendedatoms/gf3800z.lines. The terms 5s7i 1I and 5s7i 3I have equal energy and J.
sri_ground_row = (
    "   154.7590 -2.475 38.00       0.000  0.0 5s2 1S      -64616.601  1.0 z(2P)1P 89  7.75 -5.71 -7.70K12  0 0  "
    "0 0.000  0 0.000                        0 1129     0"
)
sri_singlet_in_row = (
    " 12336.4026  0.493 38.00  -43756.589  6.0 5s7i 1I     -42946.201  5.0 h(2S)1H 35  6.40 -2.30 -6.96K12  0 0  "
    "0 0.000  0 0.000                     1011 1006     0"
)
sri_triplet_in_row = (
    " 12336.4050  1.276 38.00  -43756.589  6.0 5s7i 3I     -42946.201  5.0 h(2S)1H 35  6.40 -2.30 -6.96K12  0 0  "
    "0 0.000  0 0.000                     1013 1006     0"
)
sri_singlet_out_row = (
    "   630.8078 -5.691 38.00  -43756.589  6.0 5s7i 1I     -59604.896  5.0 w(2D)3I 70  5.94 -2.30 -6.96K12  0 0  "
    "0 0.000  0 0.000                     1011  882     0"
)
sri_triplet_out_row = (
    "   630.7896 -5.001 38.00  -43756.589  6.0 5s7i 3I     -59605.354  5.0 w(2D)3H 71  5.94 -2.30 -6.96K12  0 0  "
    "0 0.000  0 0.000                     1013 1018     0"
)


def sri_pair(levels: pl.DataFrame) -> pl.DataFrame:
    """Give the Sr I levels at 43756.589 cm^-1 with J = 6."""
    return levels.lazy().filter((pl.col("energyabovegsinpercm") == 43756.589) & (pl.col("j") == 6.0)).collect()


def test_readkuruczdata_keeps_distinct_terms_with_equal_energy_and_j(tmp_path, monkeypatch):
    """The Sr I singlet and triplet at 43756.589 cm^-1 keep separate levels, weights and transitions."""
    lines = [sri_ground_row, sri_singlet_in_row, sri_triplet_in_row, sri_singlet_out_row, sri_triplet_out_row]
    levels, transitions = read_gfall_lines(tmp_path, monkeypatch, lines, atomic_number=38)
    pair = sri_pair(levels)
    assert pair.height == 2
    assert pair["g"].sum() == 26.0
    ids = {name.split(",")[0]: levelid for name, levelid in levels.select("levelname", "levelid").iter_rows()}
    assert ids["5s7i 1I"] != ids["5s7i 3I"]
    assert transitions.height == len(lines)
    for term, uppername, upperenergy, loggf_in, loggf_out in (
        ("5s7i 1I", "w(2D)3I 70", 59604.896, 0.493, -5.691),
        ("5s7i 3I", "w(2D)3H 71", 59605.354, 1.276, -5.001),
    ):
        incoming = (
            transitions.lazy()
            .filter((pl.col("lowerlevel") == ids["h(2S)1H 35"]) & (pl.col("upperlevel") == ids[term]))
            .collect()
        )
        outgoing = (
            transitions.lazy()
            .filter((pl.col("lowerlevel") == ids[term]) & (pl.col("upperlevel") == ids[uppername]))
            .collect()
        )
        assert incoming["A"].item() == pytest.approx(
            10**loggf_in / (gf_to_a_coefficient * 13 * (1e8 / (43756.589 - 42946.201)) ** 2)
        )
        assert outgoing["A"].item() == pytest.approx(
            10**loggf_out / (gf_to_a_coefficient * 11 * (1e8 / (upperenergy - 43756.589)) ** 2)
        )


# These two rows come from extendedatoms/gf3800z.lines also. The terms 5p6p 3D and 4d8d 3P have equal energy and J.
sri_5p6p_row = (
    "   229.7220 -1.390 38.00   58021.800  2.0 5p6p 3D      14504.334  1.0 5s5p 3P     7.53 -4.96 -7.29K12  0 0  "
    "0 0.000  0 0.000                     1166 1500     0"
)
sri_4d8d_row = (
    "   229.7220 -3.487 38.00   58021.800  2.0 4d8d 3P      14504.334  1.0 5s5p 3P     7.06 -3.98 -6.90K12  0 0  "
    "0 0.000  0 0.000                     1180 1500     0"
)


def test_readkuruczdata_gives_each_level_at_one_energy_and_j_its_own_parity(tmp_path, monkeypatch):
    """Two Sr I levels with equal energy and J do not share a parity: "4d8d 3P" is even, and "5p6p 3D" has none.

    The digits of "5p6p" can mean 5p6 p or 5p 6p, and these two have different parities.
    """
    levels, _ = read_gfall_lines(tmp_path, monkeypatch, [sri_ground_row, sri_5p6p_row, sri_4d8d_row], atomic_number=38)
    assert levels.height == 5
    parityof = {name.split(",")[0]: parity for name, parity in levels.select("levelname", "parity").iter_rows()}
    assert parityof["4d8d 3P"] == 0
    assert parityof["5p6p 3D"] is None


def test_readkuruczdata_logs_the_levels_that_it_keeps_separate(tmp_path, monkeypatch):
    """The log names the two levels with equal energy and J that the reader keeps separate."""
    flog = io.StringIO()
    read_gfall_lines(
        tmp_path, monkeypatch, [sri_ground_row, sri_singlet_in_row, sri_triplet_in_row], atomic_number=38, flog=flog
    )
    assert (
        "The levels '5s7i 1I,enpercm=43756.589,j=6.0' and '5s7i 3I,enpercm=43756.589,j=6.0' have equal energy and J."
        in flog.getvalue()
    )


def test_readkuruczdata_joins_a_second_spelling_to_the_level_that_has_lines_in_common(tmp_path, monkeypatch):
    """A third label with no line in common with the two terms gives no third level, and no level takes its name."""
    lines = [
        sri_ground_row,
        sri_singlet_out_row.replace("5s7i 1I", "5s7I 1I"),
        sri_singlet_in_row,
        sri_triplet_in_row,
    ]
    levels, transitions = read_gfall_lines(tmp_path, monkeypatch, lines, atomic_number=38)
    assert sorted(name.split(",")[0] for name in sri_pair(levels)["levelname"]) == ["5s7i 1I", "5s7i 3I"]
    ids = {name.split(",")[0]: levelid for name, levelid in levels.select("levelname", "levelid").iter_rows()}
    incoming = transitions.lazy().filter(pl.col("lowerlevel") == ids["h(2S)1H 35"]).collect()
    assert sorted(incoming["upperlevel"].to_list()) == sorted([ids["5s7i 1I"], ids["5s7i 3I"]])
    outgoing = transitions.lazy().filter(pl.col("upperlevel") == ids["w(2D)3I 70"]).collect()
    assert outgoing["lowerlevel"].to_list() == [ids["5s7i 1I"]]


def test_readkuruczdata_keeps_one_level_for_a_line_that_gfall_gives_two_times(tmp_path, monkeypatch):
    """One line with two spellings of a label and equal loggf gives one level and one transition."""
    repeat = sri_singlet_in_row.replace("5s7i 1I", "5s7I 1I").replace("12336.4026", "12336.4050")
    levels, transitions = read_gfall_lines(
        tmp_path, monkeypatch, [sri_ground_row, sri_singlet_in_row, repeat], atomic_number=38
    )
    pair = sri_pair(levels)
    assert pair["levelname"].to_list() == ["5s7i 1I,enpercm=43756.589,j=6.0"]
    assert pair["g"].item() == 13.0
    assert transitions.height == 2


# Each level has two spellings of its label in the zztar file, and no line in common between the two.
levels_with_two_spellings = {
    (38, 1): [(21698.482, 1.0), (37424.713, 1.0)],
    (39, 1): [(14948.994, 1.5), (15245.803, 2.5), (15328.865, 1.5), (15712.522, 3.5)],
    (39, 2): [(58263.229, 1.0), (60535.944, 2.0), (65276.02, 3.0)],
}


@pytest.mark.parametrize("ion", levels_with_two_spellings)
def test_readkuruczdata_keeps_one_level_for_two_spellings_of_a_label(monkeypatch, ion: tuple[int, int]):
    """Two spellings of one label keep one level id and one statistical weight."""
    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", PYDIR / ".." / "atomic-data-kurucz" / "test_sample")
    _, levels, _ = readkuruczdata.read_levels_and_transitions(*ion, io.StringIO())
    for energy, j in levels_with_two_spellings[ion]:
        selected = levels.lazy().filter((pl.col("energyabovegsinpercm") == energy) & (pl.col("j") == j)).collect()
        assert selected.height == 1
        assert selected["g"].item() == 2 * j + 1


def test_readkuruczdata_component_levels(tmp_path, monkeypatch):
    """Component levels merge into one level for each real level, and not into one level for each label and J."""
    component1, component2, _ = li_gfall_lines

    # no whole line names the ground level, so the mean of its components is a shift above 0
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [component1, component2])
    assert dflevels.height == 2
    assert dflevels["energyabovegsinpercm"][0] == 0.0
    assert dftransitions.height == 1

    # a component with a fraction of one has a log of 0.000, but its isotope still marks it
    fractionone = component2.replace("7-0.359  7-0.034", "7 0.000  7 0.000")
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [component1, fractionone])
    assert dflevels.height == 2
    gf = 10**0.002 * (10**-0.806 * 10**-0.034 + 1.0)
    deltae = dflevels["energyabovegsinpercm"][1] - dflevels["energyabovegsinpercm"][0]
    assert dftransitions["A"].item() == pytest.approx(gf / (gf_to_a_coefficient * 4 * (1e8 / deltae) ** 2))

    # the components of two lines between the same levels give two transitions, one for each line
    otherline = component2.replace("670.7773  0.002", "670.7773 -0.500")
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [component1, otherline])
    assert dflevels.height == 2
    deltae = dflevels["energyabovegsinpercm"][1] - dflevels["energyabovegsinpercm"][0]
    assert sorted(dftransitions["A"].to_list()) == pytest.approx(
        sorted(
            gf / (gf_to_a_coefficient * 4 * (1e8 / deltae) ** 2)
            for gf in (10**0.002 * 10**-0.806 * 10**-0.034, 10**-0.500 * 10**-0.359 * 10**-0.034)
        )
    )

    # two levels with the same label and J stay two levels
    otherlevel = [line.replace("14903.983", "15100.000") for line in (component1, component2)]
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [component1, component2, *otherlevel])
    assert dflevels["energyabovegsinpercm"].to_list()[1:] == [14903.983, 15100.0]
    assert dftransitions.height == 2


def test_readkuruczdata_drops_combined_lines_that_repeat_a_line(tmp_path, monkeypatch):
    """A combined line that repeats a whole line of the file, or that joins a level to itself, does not reach the output."""
    from artisatomic.base import IonLog

    wholeline = li_gfall_lines[2]
    # the same 2s - 3p line, also given as a component of isotope 7 (gfall08oct17 has 83 such lines in K I)
    repeat = wholeline.replace("0 0.000  0 0.000", "7-0.300  7-0.034")
    # a component between two sublevels of 3p 2P3/2, which merge into one level
    selfline = repeat.replace("       0.000  0.5 2s  2S", "   30925.640  1.5 3p  2P").replace(
        "30925.633  1.5 3p  2P", "30925.620  1.5 3p  2P"
    )
    flog = IonLog(io.StringIO())
    dflevels, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [wholeline, repeat, selfline], flog=flog)

    assert dflevels["energyabovegsinpercm"].to_list() == [0.0, 30925.633]
    gf = 10**-2.253
    assert dftransitions["A"].to_list() == pytest.approx([gf / (gf_to_a_coefficient * 4 * (1e8 / 30925.633) ** 2)])
    assert any(
        "dropped 1 combined lines that the file also gives as a whole line, and 1 combined lines that join a level"
        in line
        for line in flog.comments["transitiondata"]
    )

    # a component with another upper label is another line, although the energies, J and gf agree
    relabelled = repeat.replace("1.5 3p  2P", "1.5 3d  2P")
    _, dftransitions = read_gfall_lines(tmp_path, monkeypatch, [wholeline, relabelled])
    assert dftransitions.height == 2


def test_readkuruczdata_reads_a_space_in_place_of_the_loggf_decimal_point(tmp_path, monkeypatch):
    """The Fe I line of gfall08oct17 with the loggf "-1 72" gets -1.72, and the comment block records it."""
    from artisatomic.base import IonLog

    groundline = (
        "   152.4610 -5.661 26.00       0.000  4.0 4s2 a5D      65590.540  3.0 (2F)4p 3F   8.43 -3.78 -6.99K17  0 0  "
        "0 0.000  0 0.000                     1500 1050     0"
    )
    nopointline = (
        "   448.8906 -1 72  26.00   51739.920  2.0 4s4D5s e3D   29469.024  2.0 5Dsp3P z5P  8.23 -5.45 -7.57DRLP 0 0  "
        "0 0.000  0 0.000                     1125 1835     0"
    )
    flog = IonLog(io.StringIO())
    dflevels, dftransitions = read_gfall_lines(
        tmp_path, monkeypatch, [groundline, nopointline], atomic_number=26, flog=flog
    )

    assert dflevels["energyabovegsinpercm"].to_list() == [0.0, 29469.024, 51739.92, 65590.54]
    row = dftransitions.filter(pl.col("upperlevel") == 2)
    assert row["lowerlevel"].item() == 1
    expected_a = 10**-1.72 / (gf_to_a_coefficient * 5 * (1e8 / (51739.920 - 29469.024)) ** 2)
    assert row["A"].item() == pytest.approx(expected_a, rel=1e-12)
    assert any(
        "has a space in place of the decimal point. The reader reads it as -1.72." in line
        for line in flog.comments["transitiondata"]
    )


def test_readkuruczdata_rejects_an_ion_with_no_ground_level(tmp_path, monkeypatch):
    """A file whose ground level has only n-averaged lines must stop the run, because ARTIS takes the first level as the ground."""
    shiftedline = li_gfall_lines[2].replace("       0.000  0.5 2s  2S", "   14903.983  1.5 2p  2P")
    with pytest.raises(ValueError, match=r"is at 14903.983 cm\^-1 and not at 0"):
        read_gfall_lines(tmp_path, monkeypatch, [shiftedline])

    averagedline = li_gfall_lines[2].replace("2s  2S    ", "AVERAGE   ")
    with pytest.raises(ValueError, match="has no line between two levels that the reader can use"):
        read_gfall_lines(tmp_path, monkeypatch, [averagedline])


def test_find_gfall_keeps_a_link_below_the_data_folder(tmp_path, monkeypatch):
    """A link below the data folder must not put its target, a path of the machine, into a comment line."""
    from artisatomic.base import path_in_data_folder

    datafolder = tmp_path / "atomic-data-kurucz"
    datafolder.mkdir()
    elsewhere = tmp_path / "otherdisk"
    elsewhere.mkdir()
    (elsewhere / "gf3801.all").write_text("", encoding="utf-8")
    (datafolder / "zztar").symlink_to(elsewhere)
    monkeypatch.setattr(readkuruczdata, "kuruczdatapath", datafolder.resolve())

    assert path_in_data_folder(readkuruczdata.find_gfall(38, 1), datafolder) == "atomic-data-kurucz/zztar/gf3801.all"


def test_reduce_phixs_tables_rejects_a_table_that_is_not_finite():
    """A very large -phixsnuincrement makes the weights overflow, and the output must not get NaN values."""
    from artisatomic.phixs import reduce_phixs_tables

    tablein = np.array([[0.5, 1.0], [1.0, 0.5], [2.0, 0.1]])
    with pytest.raises(ValueError, match=r"photoionisation bin average.*Z=26 Fe I test"):
        reduce_phixs_tables({"level": tablein}, 6000.0, 100, 1e150, label="Z=26 Fe I test")


def test_write_output_files_counts_the_term_markers_apart_from_the_collision_strengths(tmp_path):
    """A -2 upsilon is a mark of the reader for a pair of J levels of one term, and not a collision strength."""
    import dataclasses

    from artisatomic.output import clear_files
    from artisatomic.output import write_output_files

    tmpargs = phixs_args(output_folder=str(tmp_path), nophixs=True)
    iondata = dataclasses.replace(
        make_iondata(1, is_top_ion=True),
        dfenergylevels=pl.DataFrame(
            {
                "levelid": [0, 1, 2],
                "energyabovegsinpercm": [0.0, 10.0, 1000.0],
                "g": [1.0, 3.0, 5.0],
                "parity": [0, 0, 1],
                "levelname": ["a_3Pe[0]", "a_3Pe[1]", "b_3Do[1]"],
            }
        ),
        dfupsilon=upsilon_frame({(0, 1): -2.0, (0, 2): 0.5, (1, 2): 0.25}),
    )
    clear_files(tmpargs)
    write_output_files(26, [iondata], tmpargs)

    transitiontext = (tmp_path / "transitiondata.txt").read_text(encoding="utf-8")
    assert (
        "# artisatomic added 2 transitions with A = 0, for level pairs that have a collision strength" in transitiontext
    )
    assert "# artisatomic added 1 transitions with A = 0 and coll_str -2, for pairs of J levels" in transitiontext


def test_write_output_files_stops_for_two_upsilon_rows_of_one_pair(tmp_path):
    """The joins of the writer would write the transition of such a pair more than once."""
    import dataclasses

    from artisatomic.output import clear_files
    from artisatomic.output import write_output_files

    tmpargs = phixs_args(output_folder=str(tmp_path), nophixs=True)
    iondata = dataclasses.replace(
        make_iondata(1, is_top_ion=True),
        dfupsilon=pl.DataFrame([(0, 1, 0.5), (0, 1, 0.7)], schema=upsilon_schema, orient="row"),
    )
    clear_files(tmpargs)
    with pytest.raises(ValueError, match=r"more than one upsilon value .* level ids 0 -> 1"):
        write_output_files(26, [iondata], tmpargs)


def test_read_ion_data_takes_the_value_of_read_coldata_for_a_pair_of_both_sources(tmp_path, monkeypatch):
    """The reader and read_coldata both give the pair (0, 1). The frame keeps one row, with the read_coldata value."""
    from artisatomic import iondata
    from artisatomic.base import EnergyLevel

    levels = [EnergyLevel("a", 0.0, 1.0, 0), EnergyLevel("b", 10000.0, 3.0, 1), EnergyLevel("c", 20000.0, 5.0, 0)]

    def read_levels_and_transitions(_atomic_number, _ion_stage, _flog):
        transitions = pl.DataFrame({"lowerlevel": [0], "upperlevel": [1], "A": [1e8]})
        return 10.0, levels, transitions, upsilon_frame({(0, 1): 0.3, (0, 2): 0.4})

    def read_coldata(_atomic_number, _ion_stage, _dfenergylevels, _args, _flog):
        return upsilon_frame({(0, 1): 5.0, (1, 2): 6.0})

    handler = iondata.Handler("stub", read_levels_and_transitions, returns_upsilons=True, read_coldata=read_coldata)
    monkeypatch.setitem(iondata.handlers, "stub", handler)
    result = iondata.read_ion_data(1, (1, "stub"), True, phixs_args(output_folder=str(tmp_path), nophixs=True))
    assert upsilon_dict(result.dfupsilon) == {(0, 1): 5.0, (0, 2): 0.4, (1, 2): 6.0}


def test_write_adata_rejects_a_first_level_above_the_lowest_level():
    """ARTIS takes the first level as the ground level, so a lower level at a later id stops the run.

    Two levels of one energy are not an error. The stable sorts of the readers keep such levels
    in the order of the file. The check runs before the writer writes any line of the ion.
    """

    def levels(energies: list[float]) -> pl.DataFrame:
        return leveltuples_to_pldataframe(
            pl.DataFrame({"levelname": ["a", "b"], "energyabovegsinpercm": energies, "g": [1.0, 3.0]})
        )

    buf = io.StringIO()
    with pytest.raises(
        ValueError, match=r"level id 0 has the energy 100.0 cm\^-1, but level id 1 has the lower energy 0.0"
    ):
        write_adata(buf, 26, 2, levels([100.0, 0.0]), 10.0, [0, 0], io.StringIO())
    assert not buf.getvalue()

    buf = io.StringIO()
    write_adata(buf, 26, 2, levels([0.0, 0.0]), 10.0, [0, 0], io.StringIO())
    assert buf.getvalue().splitlines()[0].split()[2] == "2"


def test_open_for_atomic_write_removes_the_temporary_file_when_the_replace_fails(tmp_path):
    """A replace that fails, here because the path is a folder, leaves no temporary file behind."""
    from artisatomic.base import open_for_atomic_write

    target = tmp_path / "recombrates.txt"
    target.mkdir()
    with pytest.raises(OSError, match=r"recombrates\.txt"), open_for_atomic_write(target) as fout:
        fout.write("1\n")
    assert [path.name for path in tmp_path.iterdir()] == ["recombrates.txt"]


def test_readboyledata_rejects_an_element_other_than_helium():
    """The check names the handler and the element, and it runs before the reader opens a table."""
    from artisatomic import readboyledata

    with pytest.raises(ValueError, match=r"helium \(Z=2\) only, not Z=26"):
        readboyledata.read_levels_and_transitions(26, 1, io.StringIO())


def test_parse_transition_lines_records_the_id_mismatch_for_the_comment_block():
    """A file that numbers its transitions from 0 gets one warning line in the transitiondata block."""
    from artisatomic.base import IonLog

    transition = "a-b   1.0E-01   2.0E-01   3.0E+03     1-   2       {}"
    lines = [transition.format(0), transition.format(1)]
    flog = IonLog(io.StringIO())

    assert rhd.parse_transition_lines(pl.LazyFrame({"line": lines}), Path("osc_data"), flog).height == 2
    assert flog.comments["transitiondata"] == [
        "WARNING: 2 transition ids of osc_data differ from their entry numbers. The first is id 0 at entry 1."
    ]
    assert flog.comments["adata"] == []


def test_photfilereader_skips_a_level_name_that_the_oscillator_file_lacks(tmp_path):
    """A phot file can cover a level that the oscillator file does not. Such a level gets no table.

    The reader builds no table for the name, so it does not count the name with the levels that
    have no edge. The log file gets one line for each file with such names.
    """
    from artisatomic.readhillierdata import PhotFileReader

    header = (
        "\n*****\n  header comment\n12-Oct-2009                             !Date\n"
        "1                                       !Number of energy levels\n"
        "2.0D0                                   !Screened nuclear charge\n"
        "5s2_5p6_1Se                             !Final state in ion\n"
        "0.0                                     !Excitation energy of final state\n"
        "Megabarns                               !Cross-section unit\n"
        "False                                   !Split J levels\n"
    )

    def block(levelname: str) -> str:
        return (
            f"{levelname:<40}!Configuration name\n"
            "20                                      !Type of cross-section\n"
            "2                                       !Number of cross-section points\n"
            "1.0 4.0\n2.0 1.0\n\n"
        )

    photfile = tmp_path / "phot_test"
    photfile.write_text(header + block("A") + block("B"))
    flog = io.StringIO()
    reader = PhotFileReader(56, 2, 1, [911.0], {"A": 0}, {"A": 0}, flog)
    reader.read_file(0, photfile, photfile.name)

    assert list(reader.phixstables[0]) == ["A"]
    assert not reader.levels_without_edge
    assert list(reader.levels_not_in_oscillator) == ["B"]
    assert "1 level names of phot_test are not levels of the oscillator file" in flog.getvalue()
    assert "The first is B." in flog.getvalue()
    assert "threshold energy of zero or below" not in flog.getvalue()


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_read_photoionizations_downsamples_the_co3_table_on_its_own_grid(interpolation):
    """The first Co III output value matches the weighted integral of its source segment."""
    args = phixs_args(nphixspoints=100, phixsnuincrement=0.1, phixsinterpolation=interpolation)
    phixs = readadasdata.read_photoionizations(27, 3, pl.DataFrame({"levelid": range(5)}), args, io.StringIO())

    # The source gives 33.50 eV for the edge and these cross sections for its first two points.
    energy = np.linspace(33.50, 33.50 * 1.1, 100001)
    sigma = np.interp(energy, [energy[0], energy[-1]], [9.3380692, 7.015829602])
    weight = energy**2 * np.exp(-h_over_kb_in_K_sec / h_in_ev_seconds / args.optimaltemperature * (energy - energy[0]))
    if interpolation == "linear":
        weight *= (energy[-1] - energy) / (energy[-1] - energy[0])
    expected = np.trapezoid(sigma * weight, energy) / np.trapezoid(weight, energy)
    assert 8.0 < phixs.crosssections[0][0] < 9.338
    assert phixs.crosssections[0][0] == pytest.approx(expected, rel=1e-7)
    assert phixs.crosssections[4].tolist() == [0.0] * 100
    assert phixs.targetfractions == [[(0, 1.0)]] * 5


def test_readfacdata_reads_a_compressed_file(tmp_path):
    """The header read accepts the compressed forms of a file, as the table scan does."""
    import gzip

    write_fac_fixture(tmp_path)
    plain = readfacdata.GetLevels(tmp_path / "fac.lev.asc")
    data = (tmp_path / "fac.lev.asc").read_bytes()
    (tmp_path / "fac.lev.asc").unlink()
    with gzip.open(tmp_path / "fac.lev.asc.gz", "wb") as fgzip:
        fgzip.write(data)

    assert readfacdata.GetLevels(tmp_path / "fac.lev.asc").equals(plain)


def test_readdreamdata_level_frame_keeps_the_first_mention_of_two_levels_of_one_energy():
    """Two levels of one energy get their ids in the order of their first mention in the line list.

    The lower levels of every line come before the upper levels, and a level that two lines share
    gets one id. The frame keeps the values of the line list as the keys of the join.
    """
    from artisatomic import readdreamdata

    dflines = pl.DataFrame(
        {
            "Lower_Level": [0, 0, 500],
            "Lower_Type": ["(e)", "(e)", "(o)"],
            "Lower_g": [9.0, 7.0, 3.0],
            "Upper_Level": [500, 500, 20000],
            "Upper_Type": ["(e)", "(o)", "(e)"],
            "Upper_g": [5.0, 3.0, 1.0],
        }
    )
    dflevels = readdreamdata.level_frame(dflines)

    # The two levels at 0 cm^-1 come in the order of the lines. The lower levels of every line
    # come before the upper levels. So the shared level at 500 cm^-1, which is the lower level
    # of the third line, comes before the upper level of the first line.
    assert dflevels.rows() == [
        (0, "(e)", 0, 9.0),
        (1, "(e)", 0, 7.0),
        (2, "(o)", 500, 3.0),
        (3, "(e)", 500, 5.0),
        (4, "(e)", 20000, 1.0),
    ]
    assert dflevels["levelid"].dtype == pl.Int64
    assert [level.levelname for level in readdreamdata.read_levels_data(dflevels)][:2] == [
        "enpercm=0,even,g=9.0",
        "enpercm=0,even,g=7.0",
    ]


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_reduce_phixs_tables_worker_is_accurate_where_a_bin_is_many_kt_wide(interpolation):
    """Each output value matches an independent dense integral over its basis function.

    The intervals are 52 kT wide (150 eV threshold, -optimaltemperature 1000). The last classic value is the
    average over the interval above the last point.
    """
    xgrid = output_xgrid(100, 0.03)
    temperature = 1000.0
    threshold_ryd = 150.0 / ryd_to_ev
    x = np.linspace(1.0, 4.2, 801)
    table = np.column_stack((x * threshold_ryd, x**-3 * (1 + 5 * (np.sin(37 * x) > 0.95))))
    averages = reduce_phixs_tables_worker(temperature, xgrid, table, interpolation=interpolation)
    points = xgrid[:-1] * threshold_ryd
    for index in (0, 10, 50, 99):
        if interpolation == "classic":
            low, high = xgrid[index : index + 2] * threshold_ryd
        else:
            low = points[max(index - 1, 0)]
            high = points[min(index + 1, len(points) - 1)]
        energy = np.linspace(low, high, 200001)
        basis = np.ones_like(energy)
        if interpolation == "linear":
            nodal = np.zeros(len(points))
            nodal[index] = 1
            basis = np.interp(energy, points, nodal)
        weight = energy**2 * np.exp(-h_over_kb_in_K_sec / temperature * (energy - low) * ryd_to_hz) * basis
        sigma = np.interp(energy, table[:, 0], table[:, 1])
        expected = np.trapezoid(sigma * weight, energy) / np.trapezoid(weight, energy)
        assert averages[index] == pytest.approx(expected, rel=1e-5)


def test_reduce_phixs_tables_worker_with_a_narrow_thermal_weight():
    """At 1 K and a bin width of the threshold, each Gauss node lies more than 745 kT above the bin edge.

    The weight of each bin is relative to its lowest node. A weight relative to the bin edge
    underflowed to zero at each node, and the function stopped the run.
    """
    threshold_ryd = 100.0 / ryd_to_ev
    xgrid = 1.0 + np.arange(6, dtype=float)
    table = np.array([[threshold_ryd, 1.0], [10.0 * threshold_ryd, 0.001]])
    averages = reduce_phixs_tables_worker(1.0, xgrid, table)
    assert np.all(np.isfinite(averages))
    assert np.all(averages > 0.0)
    assert averages[0] == pytest.approx(1.0, rel=1e-3)


def test_reduce_phixs_tables_worker_with_an_edge_narrower_than_a_segment():
    """At 1 K, the weight of a bin is in the first 1e-4 eV above its low edge.

    The cross section falls from 1 at 100 eV to 0 at 101 eV, so the average of the first bin is
    0.999914. Three Gauss nodes per segment gave 0.887, because each node lies far above the edge.
    """
    threshold_ryd = 100.0 / ryd_to_ev
    xgrid = 1.0 + np.arange(6, dtype=float)
    table = np.array([[threshold_ryd, 1.0], [1.01 * threshold_ryd, 0.0], [10.0 * threshold_ryd, 0.0]])
    averages = reduce_phixs_tables_worker(1.0, xgrid, table)
    assert averages[0] == pytest.approx(0.999914, rel=1e-5)


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_read_phixs_tables_evaluates_an_edge_fit_with_the_edge_of_each_level(interpolation):
    """K II 3s2_3p5_5g_3Ho is a type 2 fit, and its J levels have two edges (2.178 and 1.907 eV).

    CMFGEN evaluates the fit with the edge of each level. The reference integrates the hydrogenic source values
    with the basis function of the first output point.
    """
    if not Path(readhillierdata.hillier_ion_folder(19, 2)).is_dir():
        pytest.skip("the CMFGEN atomic data is not present")
    flog = io.StringIO()
    args = phixs_args(phixsinterpolation=interpolation)
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = readhillierdata.read_levels_and_transitions(19, 2, flog)
        phixs = readhillierdata.read_phixs_tables(19, 2, dflevels, args, flog)
    names = dflevels["levelname"].to_list()
    for angular_momentum in (6, 4, 5):
        levelid = names.index(f"3s2_3p5_5g_3Ho[{angular_momentum}]")
        edge_ryd = hc_in_ev_angstrom / dflevels["lambdaangstrom"][levelid] / ryd_to_ev
        u = np.linspace(1.0, 1.0 + args.phixsnuincrement, 100001)
        energy = edge_ryd * u
        source_u = readhillierdata.hyd_phixs_energygrid_ryd[5, 4].copy()
        source_u /= source_u[0]
        sigma = 10 ** np.interp(np.log10(u), np.log10(source_u), np.log10(readhillierdata.hyd_phixs[5, 4]))
        sigma /= edge_ryd * 5**2
        weight = energy**2 * np.exp(-h_over_kb_in_K_sec * ryd_to_hz / args.optimaltemperature * (energy - energy[0]))
        if interpolation == "linear":
            weight *= (u[-1] - u) / (u[-1] - u[0])
        expected = np.trapezoid(sigma * weight, energy) / np.trapezoid(weight, energy)
        # The reader joins the refined source points with straight lines.
        assert phixs.crosssections[levelid][0] == pytest.approx(expected, rel=1e-3)
    # fill_missing_phixs_thresholds() gives each threshold from the first target of the level
    assert np.isnan(phixs.thresholds_ev).all()


def test_shared_table_moves_to_the_edge_of_each_level():
    """A table of a type outside edge_dependent_fit_types moves to the edge of each level of its name.

    The downsample weights each bin with the absolute frequency. A level must therefore use the
    table at its own edge, and not at the edge of the first level of the name.
    """
    lambdaangstroms = [911.0, 1000.0, 0.0]
    names = ["2p_3Po[0]", "2p_3Po[1]", "2p_3Po[2]"]
    reader = readhillierdata.PhotFileReader(
        7, 3, 1, lambdaangstroms, {}, {"2p_3Po": 0}, io.StringIO(), levelnames=names
    )
    edge0_ryd = hc_in_ev_angstrom / 911.0 / ryd_to_ev
    edge1_ryd = hc_in_ev_angstrom / 1000.0 / ryd_to_ev
    table = np.column_stack([np.array([1.0, 2.0]) * edge0_ryd, [1.0, 0.125]])
    reader.phixstables[0]["2p_3Po"] = table
    reader.shared_edge_ryd[0]["2p_3Po"] = edge0_ryd

    assert reader.shared_table_at_level_edge(0, "2p_3Po", 0) is table
    moved = reader.shared_table_at_level_edge(0, "2p_3Po", 1)
    assert moved is not None
    assert moved[:, 0].tolist() == pytest.approx([edge1_ryd, 2.0 * edge1_ryd])
    assert moved[:, 1].tolist() == [1.0, 0.125]
    assert reader.shared_table_at_level_edge(0, "2p_3Po", 2) is None


@pytest.mark.parametrize("j_splitting", [False, True])
def test_read_phixs_tables_uses_each_j_level_threshold(tmp_path, monkeypatch, j_splitting):
    """A table of a name gets one downsample at each threshold of the levels of the name.

    The type 20 table has no fit that depends on the edge. The levels [1] and [2] have one threshold, so they
    share one downsample. The level [3] has no threshold and gets no table. With J splitting, each level
    has its own table. The file has no block for the last level, and a WARNING line names that level.
    """
    names = ["3d_5De[0]", "3d_5De[1]", "3d_5De[2]", "3d_5De[3]"]
    wavelengths = [911.0, 1000.0, 1000.0, 0.0]
    x = np.array([1.0, 1.015, 1.03, 1.5, 4.0])
    sigma = np.array([1.0, 3.0, 0.5, 0.1, 0.01])
    blocks = []
    for levelid, name in enumerate(names if j_splitting else ["3d_5De"]):
        amplitude = levelid + 1
        blocks.append(
            f"{name} !Configuration name\n20 !Type of cross-section\n5 !Number of cross-section points\n"
            + "".join(f"{ratio} {amplitude * value}\n" for ratio, value in zip(x, sigma, strict=True))
            + "\n"
        )
    (tmp_path / "phot_data_A").write_text(
        f"target !Final state in ion\nMegabarns !Cross-section unit\n{j_splitting} !Split J levels\n" + "".join(blocks),
        encoding="utf-8",
    )
    monkeypatch.setitem(
        readhillierdata.ions_data,
        (8, 1),
        readhillierdata.ions_data[8, 1]._replace(folder="", photfilenames=("phot_data_A",)),
    )
    monkeypatch.setattr(readhillierdata, "hillier_ion_folder", lambda *_args: str(tmp_path))
    monkeypatch.setattr(readhillierdata, "read_hyd_phixsdata", lambda: None)
    reduced_keys: list[object] = []

    def serial_map(function, tables, keys):
        reduced_keys.extend(keys)
        return list(map(function, tables, keys))

    monkeypatch.setattr("artisatomic.phixs.parallel_map", serial_map)
    levels = pl.DataFrame({"levelname": [*names, "5g_5Ge[4]"], "lambdaangstrom": [*wavelengths, 2000.0]})
    args = phixs_args()
    flog = io.StringIO()
    result = readhillierdata.read_phixs_tables(8, 1, levels, args, flog)
    assert "WARNING: 1 level has no block in a photoionisation file, so it gets no table. The first is 5g_5Ge[4]." in (
        flog.getvalue()
    )
    assert np.all(result.crosssections[4] == 0.0)
    xgrid = output_xgrid(args.nphixspoints, args.phixsnuincrement)
    for levelid in (0, 1, 2):
        amplitude = levelid + 1 if j_splitting else 1
        table = np.column_stack((x * (hc_in_ev_angstrom / wavelengths[levelid] / ryd_to_ev), amplitude * sigma))
        expected = reduce_phixs_tables_worker(args.optimaltemperature, xgrid, table)
        assert result.crosssections[levelid] == pytest.approx(expected, rel=1e-12)
    assert not np.array_equal(result.crosssections[0], result.crosssections[1])
    assert len(reduced_keys) == (3 if j_splitting else 2)
    assert np.all(result.crosssections[3] == 0.0)
    assert result.targetconfigs is not None
    assert result.targetconfigs[3] is None


def test_read_coldata_takes_a_j_line_of_an_unsplit_level_as_a_line_of_that_level():
    """C IV col_data names '5p_2Po[1/2]' and '5p_2Po[3/2]', and osc_data gives '5p_2Po' with no J.

    CMFGEN takes each such line as a line of the unsplit level and adds the lines of one pair
    (gen_omega_rd_v2.f). The two lines 2s -> 5p give 0.0260 and 0.0519 at 6000 K.
    """
    if not Path(readhillierdata.hillier_ion_folder(6, 4)).is_dir():
        pytest.skip("the CMFGEN atomic data is not present")
    flog = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(6, 4, flog)
        dfupsilon = readhillierdata.read_coldata(6, 4, dflevels, phixs_args(electrontemperature=6000), flog)
    names = dflevels["levelname"].to_list()
    upsilons = upsilon_dict(dfupsilon)
    assert upsilons[names.index("2s_2Se[1/2]"), names.index("5p_2Po")] == pytest.approx(0.0779)
    assert "The reader discarded upsilon" not in flog.getvalue()


def test_tabulated_cross_section_starts_at_the_threshold():
    """A tabulated table (types 20 to 22) loses its rows below x = 1 and gets a row at x = 1 by interpolation.

    The downsample takes the first energy of a table as its threshold. A row below the edge
    therefore moved each output value to a lower energy. N VII 5g_2Ge starts at x = 0.75.
    """
    flog = io.StringIO()
    reader = readhillierdata.PhotFileReader(7, 7, 1, [455.5], {"5g_2Ge": 0}, {"5g_2Ge": 0}, flog)
    reader.thresholdenergyryd = 2.0
    reader.pending_levelname = "5g_2Ge"
    cut = reader.start_at_threshold

    x = np.array([0.75, 0.9, 1.1, 2.0])
    energyryd, sigma = cut(x * 2.0, np.array([1.0, 0.5, 0.3, 0.1]))
    assert energyryd.tolist() == pytest.approx([2.0, 2.2, 4.0])
    # linear between x = 0.9 (0.5) and x = 1.1 (0.3)
    assert sigma.tolist() == pytest.approx([0.4, 0.3, 0.1])

    # a step at x = 1 keeps both of its rows
    energyryd, sigma = cut(np.array([0.5, 1.0, 1.0, 1.5]) * 2.0, np.array([0.0, 0.0, 1.372, 0.5]))
    assert sigma.tolist() == [0.0, 1.372, 0.5]

    # a table that ends below the threshold continues as nu^-3 from its last row
    energyryd, sigma = cut(np.array([0.5, 0.8]) * 2.0, np.array([1.0, 0.512]))
    assert energyryd.tolist() == [2.0]
    assert sigma.tolist() == pytest.approx([0.512 * 0.8**3])
    assert "continues the table as nu^-3" in flog.getvalue()

    # a table that starts at the threshold stays as it is
    table = (np.array([2.0, 3.0]), np.array([1.0, 0.5]))
    assert cut(*table) is not None
    assert cut(*table)[0] is table[0]

    # A table that starts above the threshold gets a row at the threshold, on the line through its
    # first two rows. K I starts at x = 1.01.
    energyryd, sigma = cut(np.array([1.01, 1.03, 2.0]) * 2.0, np.array([0.34, 0.30, 0.1]))
    assert energyryd.tolist() == pytest.approx([2.0, 2.02, 2.06, 4.0])
    assert sigma.tolist() == pytest.approx([0.36, 0.34, 0.30, 0.1])
    # The line of these rows is zero at x = 1.475 and below zero at the threshold. The table is zero
    # up to x = 1.475, so the downsample gets no ramp from the threshold to the first row.
    energyryd, sigma = cut(np.array([1.5, 1.6]) * 2.0, np.array([0.1, 0.5]))
    assert energyryd.tolist() == pytest.approx([2.0, 2.95, 3.0, 3.2])
    assert sigma.tolist() == [0.0, 0.0, 0.1, 0.5]
    # a first row below zero with no line that rises gives zero up to that row, and no division by zero
    assert cut(np.array([3.0]), np.array([-0.7]))[0].tolist() == pytest.approx([2.0, 3.0, 3.0])
    # a table of one row keeps its value
    assert cut(np.array([3.0]), np.array([0.7]))[1].tolist() == [0.7, 0.7]
    # two first rows at one energy give no line, so the row at the threshold has the first value
    assert cut(np.array([1.2, 1.2, 2.0]) * 2.0, np.array([0.3, 0.5, 0.1]))[1].tolist() == [0.3, 0.3, 0.5, 0.1]
    assert "starts at 1 + 0.01 times the threshold. The reader adds a row at the threshold" in flog.getvalue()
    # CMFGEN has no limit of zero, so the log does not name CMFGEN as the source of that row
    assert "starts at 1 + 0.5 times the threshold. The line through the first two rows is below zero" in flog.getvalue()


def test_write_adata_rejects_an_ion_that_artis_cannot_read():
    """An ion with no levels, a level energy that is not finite, or a bad g stops the run before any output."""

    def levels(energies: list[float], gvalues: list[float]) -> pl.DataFrame:
        return leveltuples_to_pldataframe(
            pl.DataFrame({"levelname": ["a"] * len(energies), "energyabovegsinpercm": energies, "g": gvalues})
        )

    cases = [
        (levels([], []), 10.0, "has no levels"),
        (levels([0.0, float("nan")], [1.0, 3.0]), 10.0, "not a\n? ?finite number"),
        (levels([0.0, 10.0], [1.0, 0.0]), 10.0, "finite positive number"),
        (levels([0.0, 10.0], [1.0, float("inf")]), 10.0, "finite positive number"),
        (levels([0.0], [1.0]), float("nan"), "ionisation energy nan"),
    ]
    for dflevels, ionization_energy, message in cases:
        buf = io.StringIO()
        with pytest.raises(ValueError, match=message):
            write_adata(buf, 26, 2, dflevels, ionization_energy, [0] * dflevels.height, io.StringIO())
        assert not buf.getvalue()


def test_write_transition_data_rejects_values_that_artis_cannot_read():
    """A NaN or negative A, or a collision strength that is not finite, stops the run before the header line."""
    for avalue, collstr in ((float("nan"), -1.0), (-1.0, -1.0), (1.0, float("nan")), (float("inf"), 0.5)):
        dftransitions = pl.DataFrame(
            {"lowerlevel": [0], "upperlevel": [1], "A": [avalue], "coll_str": [collstr], "forbidden": [False]}
        )
        out = io.StringIO()
        with pytest.raises(ValueError, match="not a finite number"):
            write_transition_data(out, 26, 2, dftransitions, io.StringIO())
        assert not out.getvalue()


def test_resolve_coll_str_keeps_a_nan_upsilon_for_the_writer_check():
    """Polars orders NaN above every number, so a NaN upsilon reaches coll_str, and the writer stops on it."""
    from artisatomic.output import resolve_coll_str

    dftransitions = pl.DataFrame(
        {"lowerlevel": [0], "upperlevel": [1], "A": [1.0], "forbidden": [False], "upsilon": [float("nan")]}
    ).pipe(resolve_coll_str)
    with pytest.raises(ValueError, match="collision strength that is not a finite number"):
        write_transition_data(io.StringIO(), 26, 2, dftransitions, io.StringIO())


def test_log_repeated_level_pairs():
    """Two transitions of one level pair get one counted warning, because ARTIS adds their A values."""
    from artisatomic.output import log_repeated_level_pairs

    dftransitions = pl.DataFrame(
        {
            "lowerlevel": [0, 0, 0, 1, 1, 1, 1],
            "upperlevel": [1, 1, 2, 2, 2, 3, 3],
            "A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )
    flog = IonLog(io.StringIO(), {"transitiondata": []})
    log_repeated_level_pairs(flog, dftransitions)
    # the level id 1 is in each of the three repeated pairs, and the files count the levels from 1
    assert flog.comments["transitiondata"] == [
        (
            "WARNING: the count of transitions that name the same pair of levels as the transition before them is"
            " 3. ARTIS adds the A values of such transitions into one transition. Level 2 has the most such"
            " transitions, with 3."
        )
    ]

    flog = IonLog(io.StringIO(), {"transitiondata": []})
    log_repeated_level_pairs(flog, dftransitions.unique(["lowerlevel", "upperlevel"], maintain_order=True))
    assert flog.comments["transitiondata"] == []


def test_write_phixs_data_rejects_tables_with_no_table_for_the_ground_level():
    """ARTIS stops for an ion with a table for an excited level and none for the ground level."""
    args = phixs_args(nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[0.0, 0.0], [1.0, 0.5]])
    targetfractions = [[], [(0, 1.0)]]
    thresholds = np.array([np.nan, 13.6])

    out = io.StringIO()
    with pytest.raises(ValueError, match="none for the ground level"):
        write_phixs_data(out, 27, 3, crosssections, targetfractions, thresholds, args, io.StringIO())
    assert not out.getvalue()


def test_write_phixs_data_rejects_a_target_fraction_that_prints_as_zero():
    """ARTIS stops for a target fraction that is not above zero, and it reads the printed value."""
    args = phixs_args(nphixspoints=2, phixsnuincrement=0.1)
    crosssections = np.array([[1.0, 0.5]])
    targetfractions = [[(0, 1.0 - 1e-7), (1, 1e-7)]]

    out = io.StringIO()
    with pytest.raises(ValueError, match="prints as zero"):
        write_phixs_data(out, 8, 1, crosssections, targetfractions, np.array([13.6]), args, io.StringIO())
    assert not out.getvalue()


def test_write_phixs_data_rejects_a_value_that_is_not_a_number():
    """ARTIS cannot read "nan", so a NaN target fraction or a NaN cross section stops the run."""
    args = phixs_args(nphixspoints=2, phixsnuincrement=0.1)

    with pytest.raises(ValueError, match="sum to nan"):
        write_phixs_data(
            io.StringIO(),
            8,
            1,
            np.array([[1.0, 0.5]]),
            [[(0, 1.0), (1, np.nan)]],
            np.array([13.6]),
            args,
            io.StringIO(),
        )
    # the bad table is the second table, and the check runs before the first write
    out = io.StringIO()
    with pytest.raises(ValueError, match="level id 1: a cross section is not a finite number"):
        write_phixs_data(
            out,
            8,
            1,
            np.array([[1.0, 0.5], [1.0, np.nan]]),
            [[(0, 1.0)], [(0, 1.0)]],
            np.array([13.6, 10.0]),
            args,
            io.StringIO(),
        )
    assert not out.getvalue()


def test_match_hydrogenic_phixs_gives_no_table_when_the_ground_level_has_none():
    """A ground level name with no principal quantum number gives the whole ion no table.

    ARTIS stops for an ion with a table for an excited level and none for the ground level.
    """
    rhd.read_hyd_phixsdata()
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1],
            "energyabovegsinpercm": [0.0, 1000.0],
            "g": [10.0, 2.0],
            "levelname": ["N(1S)2H 1,enpercm=0.0,j=4.5", "s1s  1S,enpercm=1000.0,j=0.5"],
        }
    )
    flog = IonLog(io.StringIO(), {"adata": [], "phixsdata": []})
    crosssections, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=27,
        energy_levels=dflevels,
        ionization_energy_ev=4 * ryd_to_ev,
        ion_handler="kurucz",
        get_level_valence_n=readkuruczdata.get_level_valence_n,
        args=phixs_args(),
        flog=flog,
    )
    assert crosssections.size == 0
    assert targetfractions == []
    assert thresholds.size == 0
    assert flog.comments["adata"][0].startswith("WARNING: the ground level gets no hydrogenic photoionisation table")
    assert flog.comments["phixsdata"] == []


def test_match_hydrogenic_phixs_records_an_ion_whose_handler_has_no_parser():
    """An ion of a handler with no parser of the principal quantum number gets a comment line in adata.txt."""
    dflevels = pl.DataFrame({"levelid": [0], "energyabovegsinpercm": [0.0], "g": [1.0], "levelname": ["level 1"]})
    flog = IonLog(io.StringIO(), {"adata": [], "phixsdata": []})
    crosssections, targetfractions, _ = match_hydrogenic_phixs(
        atomic_number=58,
        energy_levels=dflevels,
        ionization_energy_ev=4 * ryd_to_ev,
        ion_handler="mons",
        get_level_valence_n=None,
        args=phixs_args(),
        flog=flog,
    )
    assert crosssections.size == 0
    assert targetfractions == []
    comment = (
        "WARNING: This ion has no photoionisation table. Its data source gives no cross section, and the mons handler"
        " has no parser for the principal quantum number that the hydrogenic estimate needs."
    )
    assert flog.comments["adata"] == [comment]
    assert flog.comments["phixsdata"] == []


def test_match_hydrogenic_phixs_records_an_ion_with_no_level_that_gets_a_table():
    """An ion gets a comment line in adata.txt if no level of the ion gets a hydrogenic table.

    read_ion_data() gives the Kurucz parser the count of electrons of the ion. The parser reads no
    principal quantum number from the two lower level names of Co II (26 electrons).
    """
    rhd.read_hyd_phixsdata()
    dflevels = pl.DataFrame(
        {
            "levelid": [0, 1, 2],
            "energyabovegsinpercm": [0.0, 1000.0, 1e7],
            "g": [10.0, 2.0, 2.0],
            "levelname": ["N(1S)2H 1,enpercm=0.0,j=4.5", "d7 a4F,enpercm=1000.0,j=0.5", "s1s  1S,enpercm=1e7,j=0.5"],
        }
    )
    flog = IonLog(io.StringIO(), {"adata": [], "phixsdata": []})
    _, targetfractions, thresholds = match_hydrogenic_phixs(
        atomic_number=27,
        energy_levels=dflevels,
        ionization_energy_ev=4 * ryd_to_ev,
        ion_handler="kurucz",
        get_level_valence_n=functools.partial(readkuruczdata.get_level_valence_n, nelectrons=26),
        args=phixs_args(),
        flog=flog,
    )
    assert targetfractions == [[], [], []]
    assert np.isnan(thresholds).all()
    comment = (
        "WARNING: This ion has no photoionisation table. Its data source gives no cross section, and the hydrogenic"
        " estimate gives no table to the lowest 3 levels. 1 level is at or above the ionisation energy. 2 level names"
        " have no principal quantum number. 0 levels have a principal quantum number outside the hydrogenic tables."
    )
    assert flog.comments["adata"] == [comment]
    assert flog.comments["phixsdata"] == []


def test_xopen_check_extension_closes_a_compressed_file_early_with_no_thread_error(tmp_path, monkeypatch):
    """A reader that reads only the header of a .zst file must not make a thread of xopen raise.

    The zstd program makes the file, as the setup scripts do. With threads above 0, xopen read such
    a file through a pipe, and an early close gave a BrokenPipeError in most reads.
    """
    import shutil
    import subprocess  # ruff: ignore[suspicious-subprocess-import]  # the test runs the zstd program
    import threading

    zstdpath = shutil.which("zstd")
    if zstdpath is None:
        pytest.skip("the zstd program is not installed")
    values = np.random.default_rng(1).random((100_000, 2))
    filepath = tmp_path / "table.txt"
    filepath.write_text(
        "".join(f"{index:d} {first:.12e} {second:.12e}\n" for index, (first, second) in enumerate(values.tolist())),
        encoding="utf-8",
    )
    subprocess.run([zstdpath, "-q", "-15", "--rm", str(filepath)], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]

    errors: list[BaseException | None] = []
    monkeypatch.setattr(threading, "excepthook", lambda hookargs: errors.append(hookargs.exc_value))
    for _ in range(20):
        with xopen_check_extension(filepath, mode="rt", encoding="utf-8") as fin:
            assert fin.readline().startswith("0 ")
    assert errors == []


def test_rewrite_file_as_utf8_keeps_the_compression_and_leaves_no_temporary_file(tmp_path):
    """The rewrite of a compressed file gives the same compression, and no temporary file stays in the folder."""
    text = "Reference: Galavís M.E. 1998\n"
    filepath = tmp_path / "osc_data.gz"
    with xopen(filepath, "wb") as fout:
        fout.write(text.encode("iso-8859-1"))

    assert rewrite_file_as_utf8(tmp_path / "osc_data")
    with xopen(filepath, "rb") as fin:
        assert fin.read() == text.encode("utf-8")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["osc_data.gz"]


def test_atomic_weights_give_each_element_a_mass():
    """Each element has a mass. An element with no stable isotope has the mass number of its longest-lived isotope."""
    from artisatomic.base import atomic_weights
    from artisatomic.base import elsymbols

    assert len(atomic_weights) == len(elsymbols) == 119
    assert all(isinstance(mass, float) and mass > 0.0 for mass in atomic_weights[1:])
    assert (elsymbols[43], atomic_weights[43]) == ("Tc", 98.0)
    assert (elsymbols[61], atomic_weights[61]) == ("Pm", 145.0)
    assert (elsymbols[84], atomic_weights[84]) == ("Po", 209.0)
    assert (elsymbols[88], atomic_weights[88]) == ("Ra", 226.0)
    assert atomic_weights[26] == 55.845
    assert atomic_weights[4] == 9.012182


def test_leveltuples_to_pldataframe_infers_the_types_from_all_rows():
    """A column that starts with 100 integers keeps a later float, and one that starts with 100 nulls keeps a later value."""
    from artisatomic.base import EnergyLevel

    levels = [
        EnergyLevel(f"level{index}", 0 if index < 120 else 1234.5, 2, None if index < 120 else 1)
        for index in range(200)
    ]
    dflevels = leveltuples_to_pldataframe(levels)
    assert dflevels["energyabovegsinpercm"][150] == 1234.5
    assert dflevels["parity"][150] == 1


def test_get_level_parity_keeps_the_stated_parity_of_a_name_with_l_not_below_n():
    """Only a w or z merge marker overrides the parity letter at the end of a CMFGEN level name.

    Co I names two levels by their energy, and P VI has 5i and 6i levels. The test l >= n read such
    names as merged levels and removed their parity.
    """
    assert readhillierdata.get_level_parity("59947oo[11/2]") == 1
    assert readhillierdata.get_level_parity("54989ee[9/2]") == 0
    assert readhillierdata.get_level_parity("2s_2p3(3Do)3f_4De") == 0
    assert readhillierdata.get_level_parity("2s2_2p5_5i_3Ho[4]") == 1
    assert readhillierdata.get_level_parity("2s2_13w_2W") == -1
    assert readhillierdata.get_level_parity("3s2_18w_2W") == -1
    assert readhillierdata.get_level_parity("2s2_2p3(4So)5z_5Z") == -1


def test_split_coldata_row_takes_the_names_first_and_then_the_values():
    """A row with more values than the header declares keeps its level names (P II col_data, line 61)."""
    row = ["3s2_3p2_3Pe[0]-3s_3p3_3So[1]", "0.624", "0.626", "0.627", "7.355", "1", "1.539"]
    namefrom, nameto, values = readhillierdata.split_coldata_row(row)
    assert (namefrom, nameto) == ("3s2_3p2_3Pe[0]", "3s_3p3_3So[1]")
    assert values == ["0.624", "0.626", "0.627", "7.355", "1", "1.539"]

    # Ni XIV puts only a space between the two names
    assert readhillierdata.split_coldata_row(["2s2_2p3_4So", "2s2_2p3_2Do", "0.5", "0.6"]) == (
        "2s2_2p3_4So",
        "2s2_2p3_2Do",
        ["0.5", "0.6"],
    )

    # a first value with no exponent letter is a value, as in SIL/XI/19apr23/col_data
    assert readhillierdata.split_coldata_row(["2s2_1Se[0]-2p2_3Pe[1]", "6.01-04", "6.76E-04"]) == (
        "2s2_1Se[0]",
        "2p2_3Pe[1]",
        ["6.01-04", "6.76E-04"],
    )


def test_join_split_tens_digits_joins_only_a_digit_before_a_number_below_ten():
    """The P II file gives a value of 10 or more as a tens digit and the rest (PHOS/II/19apr23/col_data, line 129)."""
    values = ["8.380", "9.574", "1", "0.660", "1", "4.933", "1", "7.964"]
    values += ["2", "0.454", "2", "5.422", "3", "0.998", "3", "6.679"]
    assert readhillierdata.join_split_tens_digits(values) == [
        "8.380",
        "9.574",
        "10.660",
        "14.933",
        "17.964",
        "20.454",
        "25.422",
        "30.998",
        "36.679",
    ]
    # an ordinary row stays as it is
    for ordinary in (
        ["0.624", "0.626", "7.355"],  # no plain digit
        ["1.0D0", "1.0D0"],  # an exponent with D
        ["9.31E-01", "1.01E+00"],  # an exponent with E
        ["0.5", "1"],  # a digit at the end
        ["1", "10.5"],  # a digit before a value of 10 or more
        ["1", "2"],  # a digit before a digit
        ["0", "1.539"],  # the digit 0
        ["12", "1.539"],  # two digits
    ):
        assert readhillierdata.join_split_tens_digits(ordinary) == ordinary


def test_read_coldata_joins_the_split_values_of_p2():
    """P II gets 11.539 at 1e6 K, and not the tens digit 1. A value after an earlier split stays in its column.

    Line 61 of the file gives '7.355 1  1.539' for 8e5 K and 1e6 K. Line 129 gives its first value in
    two tokens at 1e5 K. Each split moves the later tokens one position to the right.
    """
    cmfgen_corpus_or_skip()
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = readhillierdata.read_levels_and_transitions(15, 2, io.StringIO())
    levelid = {name: index for index, name in enumerate(dflevels["levelname"].to_list())}
    line61 = (levelid["3s2_3p2_3Pe[0]"], levelid["3s_3p3_3So[1]"])
    line129 = (levelid["3s2_3p2_3Pe[2]"], levelid["3s2_3p_3d_3Do[3]"])

    for temperature, expected61, expected129 in (
        (8e4, 0.891, 9.574),
        (1e5, 0.966, 10.660),
        (2e5, 1.293, 14.933),
        (8e5, 7.355, 30.998),
        (1e6, 11.539, 36.679),
    ):
        stream = io.StringIO()
        flog = IonLog(stream, {"adata": [], "transitiondata": [], "phixsdata": []})
        with contextlib.redirect_stdout(io.StringIO()):
            dfupsilon = readhillierdata.read_coldata(15, 2, dflevels, phixs_args(electrontemperature=temperature), flog)
        upsilons, log = upsilon_dict(dfupsilon), stream.getvalue()
        assert upsilons[line61] == pytest.approx(expected61)
        assert upsilons[line129] == pytest.approx(expected129)
        # the warning of a row with more values than the header
        assert "and its header declares" not in log
        # the file gives a split value in six rows
        assert log.count("as a tens digit and the rest of the number") == 6
        assert (
            "gives 1 value of 3s2_3p2_3Pe[0] -> 3s_3p3_3So[1] as a tens digit and the rest of the number. For"
            " example, the tokens '1' and '1.539' give 11.539." in log
        )
        assert "the tokens '1' and '0.660' give 10.660." in log


def read_small_coldata(
    tmp_path: Path,
    monkeypatch,
    rows: list[str],
    temperature: float,
    ion: tuple[int, int] = (15, 2),
    count: int | None = None,
    headercomment: str = "",
) -> tuple[pl.DataFrame, str]:
    """Read a collision data file with three temperatures and the levels A, B and C. Give the frame and the log.

    The ion selects the rules of read_coldata(). The default is P II, whose file splits a value in two tokens.
    The file declares the count of the rows if count is None. It has no count line if count is negative.
    """
    if count is None:
        count = len(rows)
    coldata = (
        (f"{count:d}                               !Number of transitions\n" if count >= 0 else "")
        + "3                               !Number of T values OMEGA tabulated at\n"
        "1.0                             !Scaling factor for OMEGA (non-FILE values).\n"
        f"    Transition\\T      0.10D0    1.00D0    10.0D0{headercomment}\n"
    ) + "".join(f"{row}\n" for row in rows)
    filepath = tmp_path / "col_data"
    filepath.write_text(coldata, encoding="utf-8")
    monkeypatch.setattr(
        readhillierdata, "xopen_check_extension", lambda _filename, **_kwargs: filepath.open(encoding="utf-8")
    )
    dflevels = pl.DataFrame({"levelname": ["A", "B", "C"], "g": [1.0, 3.0, 5.0]})
    stream = io.StringIO()
    flog = IonLog(stream, {"adata": [], "transitiondata": [], "phixsdata": []})
    with contextlib.redirect_stdout(io.StringIO()):
        dfupsilon = readhillierdata.read_coldata(*ion, dflevels, phixs_args(electrontemperature=temperature), flog)
    return dfupsilon, stream.getvalue()


def test_read_coldata_keeps_the_tokens_of_a_row_with_the_count_of_the_header(tmp_path, monkeypatch):
    """A plain digit in a row with the count of the header is a value, and not a tens digit."""
    for temperature, expected in ((1e3, 1.0), (1e4, 0.5), (1e5, 2.0)):
        dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, ["A-B     1     0.500     2.000"], temperature)
        assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(expected)}
        assert "tens digit" not in log


def test_read_coldata_reports_a_row_with_no_dash_between_the_names(tmp_path, monkeypatch):
    """The Ni XIV file has only a space between the two names. The reader takes the row, and CMFGEN does not."""
    dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, ["A B     1.000     0.500     2.000"], 1e4, ion=(26, 2))
    assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(0.5)}
    assert "gives A and B with no dash between the two names" in log
    for row in ("A-B     1.000     0.500     2.000", "A - B   1.000     0.500     2.000"):
        assert "no dash" not in read_small_coldata(tmp_path, monkeypatch, [row], 1e4, ion=(26, 2))[1]


def test_read_coldata_joins_no_tokens_outside_the_split_tens_digit_ions(tmp_path, monkeypatch):
    """Only the P II file splits a value. In the file of a different ion, a plain digit is a value of its own."""
    assert (26, 2) not in readhillierdata.coldata_split_tens_digit_ions
    for temperature, expected in ((1e3, 1.0), (1e4, 0.5), (1e5, 2.0)):
        dfupsilon, log = read_small_coldata(
            tmp_path, monkeypatch, ["A-B     1     0.500     2.000     99.000"], temperature, ion=(26, 2)
        )
        assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(expected)}
        assert "gives 4 values for A -> B, and its header declares 3" in log
        assert "tens digit" not in log


def test_read_coldata_rejects_a_row_whose_joined_values_do_not_match_the_header(tmp_path, monkeypatch):
    """A row that has more values than the header after the join stops the run."""
    rows = ["A-B     0.624     7.355 1  1.539", "A-C     0.624     7.355 1  1.539     2.000"]
    with pytest.raises(
        ValueError, match=r"gives 5 tokens for A -> C\. .* the row has 4 values, but the header declares 3"
    ):
        read_small_coldata(tmp_path, monkeypatch, rows, 1e5)


def test_read_coldata_rejects_a_row_with_fewer_values_than_the_header(tmp_path, monkeypatch):
    """A short row stops the run also at a temperature whose column the row gives."""
    with pytest.raises(ValueError, match=r"gives 2 values for A -> B, but the header declares 3"):
        read_small_coldata(tmp_path, monkeypatch, ["A-B     0.5     0.6"], 1e3)


def test_read_coldata_reads_the_si11_value_with_no_exponent_letter():
    """Line 18 of SIL/XI/19apr23/col_data gives 6.01-04 at 1e7 K, which Fortran input reads as 6.01E-04."""
    cmfgen_corpus_or_skip()
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, _ = readhillierdata.read_levels_and_transitions(14, 11, io.StringIO())
    levelid = {name: index for index, name in enumerate(dflevels["levelname"].to_list())}
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    with contextlib.redirect_stdout(io.StringIO()):
        dfupsilon = readhillierdata.read_coldata(14, 11, dflevels, phixs_args(electrontemperature=1e7), flog)
    assert upsilon_dict(dfupsilon)[levelid["2s2_1Se[0]"], levelid["2p2_3Pe[1]"]] == pytest.approx(6.01e-4)


def test_fortran_float_reads_an_exponent_with_no_letter():
    """Fortran input reads 6.01-04 as 6.01E-04. A text that is not a number still raises."""
    assert fortran_float("6.01-04") == pytest.approx(6.01e-4)
    assert fortran_float("6.01+04") == pytest.approx(6.01e4)
    assert fortran_float("-.5-1") == pytest.approx(-0.05)
    assert fortran_float("1.5D-3") == pytest.approx(1.5e-3)
    assert fortran_float("9.31E-01") == pytest.approx(0.931)
    for text in ("6.01-", "A-B", "1-2-3", "--1", "1.0D"):
        with pytest.raises(ValueError, match="could not convert"):
            fortran_float(text)


def cmfgen_corpus_or_skip() -> None:
    """Skip a test that reads the CMFGEN data where the data is not present."""
    if not Path(readhillierdata.hillier_ion_folder(26, 2)).is_dir():
        pytest.skip("the CMFGEN atomic data is not present")


def test_read_coldata_converts_a_log10_temperature_header():
    """The Ne V header gives log10(T/K), so the reader takes the column at 10^3.8 K for 6000 K, and not 1000 K."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(10, 5, flog)
    readhillierdata.read_coldata(10, 5, dflevels, phixs_args(electrontemperature=6000), flog)
    assert any(
        line.startswith("The collision strengths are the values at 6309.57 K.")
        for line in flog.comments["transitiondata"]
    )


def test_read_coldata_takes_no_value_from_a_file_that_declares_no_transitions():
    """The Co I collision file declares 0 transitions and gives six placeholder lines, which CMFGEN ignores."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(27, 1, flog)
    dfupsilon = readhillierdata.read_coldata(27, 1, dflevels, phixs_args(), flog)
    assert dfupsilon.is_empty()
    assert any("declares 0 transitions but has 6 lines" in line for line in flog.comments["transitiondata"])
    assert not any("values at" in line for line in flog.comments["transitiondata"])


def test_read_coldata_says_that_a_file_with_no_transitions_gives_no_value(tmp_path, monkeypatch):
    """A file that declares 0 transitions and has no rows gives a comment, and no temperature of the values."""
    dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, [], 1e4)
    assert dfupsilon.is_empty()
    assert "The collision data file declares 0 transitions and gives no collision strength." in log
    assert "values at" not in log
    assert "gives these temperatures" not in log


def test_collision_readers_take_all_lines_of_the_c1_file():
    """The C I collision file declares 3 transitions and gives 7 lines. CMFGEN reads only the first 3 lines."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(6, 1, flog)
    upsilondict = upsilon_dict(readhillierdata.read_coldata(6, 1, dflevels, phixs_args(), flog))
    # the levels 0 to 5 are 3Pe[0], 3Pe[1], 3Pe[2], 1De[2], 1Se[0] and 5So[2]
    pairs_with_value = {pair for pair, upsilon in upsilondict.items() if upsilon > 0.0}
    assert pairs_with_value == {*itertools.combinations(range(5), 2), (0, 5), (1, 5), (2, 5)}
    warning = (
        "WARNING: The collision data file declares 3 transitions but has 7 lines. The reader takes all 7 lines, because"
        " the declared count is out of date. CMFGEN takes only the first 3 lines."
    )
    assert warning in flog.comments["transitiondata"]
    assert readhillierdata.collision_file_level_names(6, 1) == {
        "2s2_2p2_3Pe[0]",
        "2s2_2p2_3Pe[1]",
        "2s2_2p2_3Pe[2]",
        "2s2_2p2_3Pe",
        "2s2_2p2_1De",
        "2s2_2p2_1Se",
        "2s_2p3_5So",
    }


@pytest.mark.parametrize(
    ("count", "rows", "pairs", "names", "logtext"),
    [
        (0, ["A-B"], [], set(), "declares 0 transitions but has 1 line. The reader takes no"),
        (1, ["A-B", "A-C"], [(0, 1)], {"A", "B"}, "declares 1 transition but has 2 lines. The reader takes only the"),
        # a blank line is not a row
        (2, ["A-B", "", "A-C", "B-C"], [(0, 1), (0, 2)], {"A", "B", "C"}, "declares 2 transitions but has 3 lines"),
        # a header or a keyword after the declared rows has no effect
        (1, ["A-B", "Transition\\T 0.2 2.0 20.0", "A-C"], [(0, 1)], {"A", "B"}, "has 3 lines"),
        (1, ["A-B", "2.0 !Scaling factor for OMEGA (non-FILE values)."], [(0, 1)], {"A", "B"}, "has 2 lines"),
        (1, ["A-B", "0 !Number of transitions", "A-C"], [(0, 1)], {"A", "B"}, "declares 1 transition but has 3 lines"),
        (1, ["A-B", "5 !Number of transitions", "A-C"], [(0, 1)], {"A", "B"}, "declares 1 transition but has 3 lines"),
    ],
)
def test_collision_readers_take_no_row_after_the_declared_count(
    tmp_path, monkeypatch, count, rows, pairs, names, logtext
):
    """read_coldata() and collision_file_level_names() take the same rows as CMFGEN."""
    rows = [f"{row}  1.000  0.500  2.000" if re.fullmatch(r"[A-C]-[A-C]", row) else row for row in rows]
    dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, rows, 1e4, count=count)
    assert sorted(upsilon_dict(dfupsilon)) == pairs
    assert logtext in log
    assert log.count("The collision strengths are the values at") == (0 if count == 0 else 1)
    monkeypatch.setattr(readhillierdata, "find_file_check_extension", lambda _filename: tmp_path / "col_data")
    assert readhillierdata.collision_file_level_names(15, 2) == names


def test_collision_readers_take_each_row_of_a_file_with_no_count_line(tmp_path, monkeypatch):
    """A file with no '!Number of transitions' line gives each of its rows, with a warning."""
    rows = ["A-B  1.000  0.500  2.000", "A-C  1.000  0.500  2.000"]
    dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, rows, 1e4, count=-1)
    assert sorted(upsilon_dict(dfupsilon)) == [(0, 1), (0, 2)]
    assert "has no '!Number of transitions' line" in log
    monkeypatch.setattr(readhillierdata, "find_file_check_extension", lambda _filename: tmp_path / "col_data")
    assert readhillierdata.collision_file_level_names(15, 2) == {"A", "B", "C"}


def test_collision_readers_name_a_file_that_is_not_utf8(tmp_path, monkeypatch):
    """A folder with no conversion to utf-8 stops the run, and the message gives the setup script."""
    coldatafile = tmp_path / "col_data"
    coldatafile.write_bytes("Mel\u00e9ndez\n".encode("iso-8859-1"))
    monkeypatch.setattr(readhillierdata, "coldata_filename", lambda *_ion: coldatafile)
    with pytest.raises(ValueError, match=r"col_data is not utf-8\. .*setup_cmfgen_data\.sh"):
        readhillierdata.collision_file_level_names(28, 4)


@pytest.mark.parametrize("comment", ["! 0.5D0", "!0.5D0"])
def test_read_coldata_cuts_the_header_at_a_comment(tmp_path, monkeypatch, comment):
    """A comment mark can be a token of its own, or the start of a token."""
    rows = ["A-B  1.000  0.500  2.000"]
    dfupsilon, log = read_small_coldata(tmp_path, monkeypatch, rows, 1e5, headercomment=f" {comment} 1.0D0")
    assert upsilon_dict(dfupsilon) == {(0, 1): pytest.approx(2.0)}
    assert "The header comments out some temperatures." in log


def test_read_coldata_rejects_a_second_count_line_between_the_rows(tmp_path, monkeypatch):
    """A count line inside the declared rows stops the run. It does not end the table without an error."""
    rows = ["A-B  1.000  0.500  2.000", "0 !Number of transitions", "A-C  1.000  0.500  2.000"]
    with pytest.raises(ValueError, match="gives 0 values for 0 -> !Number"):
        read_small_coldata(tmp_path, monkeypatch, rows, 1e4, count=2)


def test_read_coldata_adds_a_second_line_in_the_same_order():
    """The Fe I collision file gives 3d6_4s2_a5De[4]-3d7(4F)4s_a5Fe[3] two times, and CMFGEN adds the two values."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(26, 1, flog)
    upsilondict = upsilon_dict(
        readhillierdata.read_coldata(26, 1, dflevels, phixs_args(electrontemperature=6000), flog)
    )
    # the values at 3981 K, the temperature of the file that is nearest to 6000 K
    assert upsilondict[0, 7] == pytest.approx(1.260e-01 + 3.440e-02)
    assert any(
        "The reader adds the new value 3.44e-02 to the collision strength 1.26e-01, as CMFGEN does." in line
        for line in flog.comments["transitiondata"]
    )


def test_read_coldata_takes_the_later_order_of_a_pair_in_the_two_orders():
    """The Ni IV collision file gives 4He[7/2]-4He[11/2] and later 4He[11/2]-4He[7/2]. CMFGEN uses the later line."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(28, 4, flog)
    upsilondict = upsilon_dict(
        readhillierdata.read_coldata(28, 4, dflevels, phixs_args(electrontemperature=6000), flog)
    )
    levelnames = dflevels["levelname"].to_list()
    assert levelnames[30] == "3d6(3H)4s_4He[11/2]"
    assert levelnames[32] == "3d6(3H)4s_4He[7/2]"
    # the values at 8000 K: 1.04E+01 in the first line of the pair, and 1.66E+00 in the line with the other order
    assert upsilondict[30, 32] == pytest.approx(1.66)
    # 3d7_4Fe[9/2]-3d6(3H)4s_4He[7/2] has two lines in one order, 3.15E-01 and 1.74E+00
    assert upsilondict[0, 32] == pytest.approx(3.15e-01 + 1.74)
    assert any(
        "in the two orders of its levels. The reader takes the new value 1.66e+00 in place of the collision strength"
        " 1.04e+01, as CMFGEN does." in line
        for line in flog.comments["transitiondata"]
    )


@pytest.mark.parametrize(("ion_stage", "otherion"), [(2, "Ne III"), (3, "Ne IV")])
def test_read_coldata_names_the_ion_of_the_fluorine_collision_file(ion_stage, otherion):
    """The reader reads no collision data file for F II and F III, and the comment names the ion of the CMFGEN file."""
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    dfupsilon = readhillierdata.read_coldata(9, ion_stage, pl.DataFrame(), phixs_args(), flog)
    assert dfupsilon.is_empty()
    comment = (
        "The reader reads no collision data file for this ion. The collision data file of CMFGEN for this ion holds"
        f" the values of {otherion}."
    )
    assert flog.comments["transitiondata"] == [comment]


def test_read_levels_keeps_a_level_that_only_the_collision_file_names():
    """Ca VIII 3s_3p(3P)3d_4Fo[7/2] has no radiative transition, but its collision data stays."""
    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    _, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(20, 8, flog)
    assert "3s_3p(3P)3d_4Fo[7/2]" in dflevels["levelname"].to_list()
    readhillierdata.read_coldata(20, 8, dflevels, phixs_args(), flog)
    assert not any(line.startswith("The reader discarded upsilon") for line in flog.comments["transitiondata"])


def test_read_levels_takes_the_nist_ionisation_energy_for_sc_i():
    """The Sc I header gives 8.0166 eV, the limit to an excited Sc II level. The reader takes NIST and moves Lam(A)."""
    from artisatomic.base import get_nist_ionization_energies_ev

    cmfgen_corpus_or_skip()
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    ionization_energy_ev, dflevels, _ = readhillierdata.read_levels_and_transitions_from_file(21, 1, flog)
    nist_ev = get_nist_ionization_energies_ev()[21, 1]
    assert ionization_energy_ev == nist_ev
    # the ground level threshold is the ionisation energy, to the four figures of Lam(A)
    assert hc_in_ev_angstrom / dflevels["lambdaangstrom"][0] == pytest.approx(nist_ev, rel=1e-3)
    # a level above the NIST limit has a negative Lam(A), as CMFGEN writes it
    above = dflevels.filter(pl.col("energyabovegsinpercm") * hc_in_ev_cm > nist_ev + 0.01)
    assert not above.is_empty()
    assert (above["lambdaangstrom"] < 0.0).all()


def test_read_levels_and_transitions_names_an_ion_that_cmfgen_lacks():
    """An ion outside ions_data stops with a message that names the handler and the ion, and not a bare KeyError."""
    with pytest.raises(ValueError, match=r"cmfgen handler has no data for Z=23 ion_stage=1"):
        readhillierdata.read_levels_and_transitions_from_file(23, 1, io.StringIO())
    with pytest.raises(ValueError, match=r"Z=29 ion_stage=2"):
        readhillierdata.read_levels_and_transitions_from_file(29, 2, io.StringIO())


def test_kurucz_get_level_valence_n_with_the_electron_count():
    """With the electron count of the ion, a label that gives only counts gets the lowest n outside the core."""
    valence_n = readkuruczdata.get_level_valence_n
    # Co I 3d7 4s2 and Co III 3d7: the counts sum to the electrons outside the argon core
    assert valence_n("d7s2 a4F,enpercm=0.0,j=4.5", nelectrons=27) == 4
    assert valence_n("d7 a4F,enpercm=0.0,j=4.5", nelectrons=25) == 3
    # Ca V 3s2 3p4: the parser read the count 2 as n
    assert valence_n("s2p4 3P,enpercm=0.0,j=2.0", nelectrons=16) == 3
    # C I 2p 3s: the counts also sum to 4, but 2p then 2s is not in the order of a label
    assert valence_n("p3s 3P,enpercm=60000.0,j=1.0", nelectrons=6) == 3
    # Y I 4d 5s2 gives its n, and the counts 5 + 2 do not sum to 3
    assert valence_n("d5s2 a2D,enpercm=0.0,j=1.5", nelectrons=39) == 5
    # Ce I 4f 5d2 6s
    assert valence_n("fd2s 1G,enpercm=0.0,j=4.0", nelectrons=58) == 6
    # an n below the lowest n of the orbital outside the core is a count read as n
    assert valence_n("2p 2P,enpercm=1000.0,j=0.5", nelectrons=13) is None
    # without the electron count, the parser reads the label alone
    assert valence_n("d7s2 a4F,enpercm=0.0,j=4.5") == 7


def test_kurucz_label_parity_reads_each_configuration_word():
    """Y I "5s2 5p z2P" is odd: the parity comes from all the words before the term."""
    assert readkuruczdata.kurucz_label_parity("5s2 5p z2P") == 1
    assert readkuruczdata.kurucz_label_parity("sp6 10p 1P") == 1
    assert readkuruczdata.kurucz_label_parity("5s2 a1S") == 0
    assert readkuruczdata.kurucz_label_parity("3s *5S") == 1


def kurucz_rows(**columns: list[float]) -> pl.DataFrame:
    """Build gfall rows with the columns that the J functions read."""
    base = {
        "label_lower": ["a"] * len(columns["j_lower"]),
        "label_upper": ["b"] * len(columns["j_lower"]),
        "loggf": [0.0] * len(columns["j_lower"]),
    }
    return pl.DataFrame({**base, **columns})


def test_kurucz_round_j_to_half_integers():
    """A J that is not a multiple of 1/2 gets the nearest J with the 2J parity of the ion (Eu I J = 6.6)."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[0.0, 0.0],
        j_lower=[3.5, 3.5],
        energyabovegsinpercm_upper=[13778.68, 20000.0],
        j_upper=[6.6, 4.5],
    )
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    # Eu I has 63 electrons, so 2J is odd: 6.6 becomes 6.5
    result = readkuruczdata.round_j_to_half_integers(dfgfall, 63, flog)
    assert result["j_upper"].to_list() == [6.5, 4.5]
    assert flog.comments["adata"][0].startswith("WARNING: On 1 line, the file gives a J that is not a multiple of 1/2")
    # an even count of electrons gives an even 2J: 6.6 becomes 7.0
    assert readkuruczdata.round_j_to_half_integers(dfgfall, 62, io.StringIO())["j_upper"][0] == 7.0


def test_kurucz_drop_lines_of_a_second_ground_j():
    """One row that gives the ground level another J (S I 3p4 3P J = 0 at 0 cm^-1) loses its line."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[0.0, 0.0, 0.0, 396.055],
        j_lower=[2.0, 2.0, 0.0, 1.0],
        energyabovegsinpercm_upper=[50000.0, 51000.0, 74976.14, 50000.0],
        j_upper=[1.0, 2.0, 1.0, 1.0],
    )
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    result = readkuruczdata.drop_lines_of_a_second_ground_j(dfgfall, flog)
    assert result["j_lower"].to_list() == [2.0, 2.0, 1.0]
    assert "keeps J = 2.0" in flog.comments["adata"][0]
    # one J at 0 cm^-1 changes nothing
    assert readkuruczdata.drop_lines_of_a_second_ground_j(result, io.StringIO()).equals(result)


def test_kurucz_merge_levels_at_near_energies():
    """A level at two near energies gets the energy of most lines (Y I 'd25s a4P' J = 0.5 at 15221.633 and 15221.663)."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[15221.633, 15221.633, 15221.663, 15221.663, 15221.9, 15221.663],
        j_lower=[0.5, 0.5, 0.5, 1.5, 0.5, 0.5],
        energyabovegsinpercm_upper=[30000.0, 31000.0, 32000.0, 33000.0, 34000.0, 35000.0],
        j_upper=[1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
    ).with_columns(label_lower=pl.Series(["a", "a", "a", "a", "a", "c"]))
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    result = readkuruczdata.merge_levels_at_near_energies(dfgfall, flog)
    # the rows with another J, with an energy 0.237 cm^-1 above, and with another label keep their energy
    assert result["energyabovegsinpercm_lower"].to_list() == [
        15221.633,
        15221.633,
        15221.633,
        15221.663,
        15221.9,
        15221.663,
    ]
    assert result.drop("energyabovegsinpercm_lower").equals(dfgfall.drop("energyabovegsinpercm_lower"))
    expected = (
        "The file gives 1 level at two or more energies, each 0.05 cm^-1 or less above the energy before it. The reader"
        " gives each such level the energy that most lines give, and a level at 0 cm^-1 keeps that energy. For example,"
        " 'a' J = 0.5 at 15221.663 cm^-1 gets 15221.633 cm^-1."
    )
    assert flog.comments["adata"] == [expected]
    assert flog.comments["transitiondata"] == [expected]
    # a level that is the upper level of one line and the lower level of another line gets one energy
    chain = kurucz_rows(
        energyabovegsinpercm_lower=[0.0, 0.0, 100.004],
        j_lower=[1.0, 1.0, 1.0],
        energyabovegsinpercm_upper=[100.0, 100.0, 500.0],
        j_upper=[1.0, 1.0, 1.0],
    ).with_columns(label_lower=pl.Series(["a", "a", "b"]))
    merged = readkuruczdata.merge_levels_at_near_energies(chain, io.StringIO())
    assert merged["energyabovegsinpercm_lower"].to_list() == [0.0, 0.0, 100.0]
    # the upper energy changes if more lines give the level at its lower energy
    extra = chain.tail(1)
    morelower = pl.concat([chain, *(extra.with_columns(energyabovegsinpercm_upper=pl.lit(e)) for e in (600.0, 700.0))])
    merged = readkuruczdata.merge_levels_at_near_energies(morelower, io.StringIO())
    assert merged["energyabovegsinpercm_upper"].to_list() == [100.004, 100.004, 500.0, 600.0, 700.0]
    # a gap of exactly 0.050 cm^-1 merges, also where the float difference is 0.0500000000011
    gap = chain.with_columns(energyabovegsinpercm_upper=pl.Series([15221.633, 15221.633, 9e4]))
    gap = gap.with_columns(energyabovegsinpercm_lower=pl.Series([0.0, 0.0, 15221.683]))
    merged = readkuruczdata.merge_levels_at_near_energies(gap, io.StringIO())
    assert merged["energyabovegsinpercm_lower"].to_list() == [0.0, 0.0, 15221.633]
    # a level with no J keeps its energies, and the log reports no merge
    nullj = chain.with_columns(j_upper=pl.lit(None, dtype=pl.Float64), j_lower=pl.lit(None, dtype=pl.Float64))
    flognull = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    assert readkuruczdata.merge_levels_at_near_energies(nullj, flognull).equals(nullj)
    assert flognull.comments["adata"] == []
    # equal counts of lines keep the lowest energy, and a file with no such level stays as it is
    tie = chain.filter(pl.col("energyabovegsinpercm_upper") == 500.0).vstack(chain.head(1))
    assert readkuruczdata.merge_levels_at_near_energies(tie, io.StringIO())["energyabovegsinpercm_lower"][0] == 100.0
    assert readkuruczdata.merge_levels_at_near_energies(result, io.StringIO()).equals(result)
    # a level at 0 cm^-1 keeps that energy, also if more lines give another energy (Sc I has lines from 0.01 cm^-1)
    ground = kurucz_rows(
        energyabovegsinpercm_lower=[0.0, 0.01, 0.01],
        j_lower=[1.5, 1.5, 1.5],
        energyabovegsinpercm_upper=[100.0, 200.0, 300.0],
        j_upper=[1.5, 1.5, 1.5],
    )
    merged = readkuruczdata.merge_levels_at_near_energies(ground, io.StringIO())
    assert merged["energyabovegsinpercm_lower"].to_list() == [0.0, 0.0, 0.0]


def test_kurucz_merge_levels_at_near_energies_merges_a_chain_wider_than_the_limit():
    """Three energies 0.04 cm^-1 apart are one level, although the first and the last are 0.08 cm^-1 apart."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[100.0, 100.04, 100.04, 100.08],
        j_lower=[1.0, 1.0, 1.0, 1.0],
        energyabovegsinpercm_upper=[500.0, 600.0, 700.0, 800.0],
        j_upper=[1.0, 1.0, 1.0, 1.0],
    )
    merged = readkuruczdata.merge_levels_at_near_energies(dfgfall, io.StringIO())
    # the level gets 100.04 cm^-1, because two lines give that energy
    assert merged["energyabovegsinpercm_lower"].to_list() == [100.04, 100.04, 100.04, 100.04]


def test_kurucz_merge_levels_at_near_energies_drops_a_line_from_a_level_to_itself():
    """A line between two near energies of one level joins that level to itself after the merge."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[100.0, 100.0],
        j_lower=[1.0, 1.0],
        energyabovegsinpercm_upper=[100.004, 500.0],
        j_upper=[1.0, 1.0],
    ).with_columns(label_upper=pl.Series(["a", "b"]))
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    merged = readkuruczdata.merge_levels_at_near_energies(dfgfall, flog)
    assert merged.equals(dfgfall.tail(1))
    assert flog.comments["transitiondata"][-1] == (
        "After the merge, the two levels of 1 line are the same level. The reader drops each such line."
    )


def test_kurucz_merge_levels_at_near_energies_exchanges_the_levels_of_a_reversed_line():
    """A merge that moves the lower level of a line above its upper level makes it the upper level."""
    dfgfall = kurucz_rows(
        energyabovegsinpercm_lower=[100.0, 100.04, 100.04],
        j_lower=[1.0, 1.0, 1.0],
        energyabovegsinpercm_upper=[100.02, 500.0, 600.0],
        j_upper=[2.0, 2.0, 2.0],
    )
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    merged = readkuruczdata.merge_levels_at_near_energies(dfgfall, flog)
    assert merged.row(0) == ("b", "a", 0.0, 100.02, 2.0, 100.04, 1.0)
    assert merged.tail(2).equals(dfgfall.tail(2))
    assert flog.comments["transitiondata"][-1] == (
        "After the merge, the lower level of 1 line is above the upper level. The reader exchanges the two levels of"
        " each such line."
    )


def test_kurucz_reader_rejects_a_file_of_another_ion(monkeypatch):
    """A gfall file of another ion stops the read, and does not give its levels to the requested ion."""
    srii = readkuruczdata.find_gfall(38, 1)
    monkeypatch.setattr(readkuruczdata, "find_gfall", lambda *_: srii)
    with pytest.raises(ValueError, match=r"holds the lines of Z=38 ion_stage=2, and not of Z=38 ion_stage=1"):
        readkuruczdata.read_levels_and_transitions(38, 1, io.StringIO())


def test_read_adf04_ends_the_collision_block_at_a_comment_line(tmp_path):
    """A comment line ends the collision block, as in the Co III file of Tyndall, which has no -1 row."""
    filepath = tmp_path / "1_1.adf04"
    rows = ["   2   1 6.27+08 4.29-01 5.29-01"]
    filepath.write_text(
        "\n".join([hydrogen_header, *hydrogen_levels, "   -1", two_temperatures, *rows, "C---", "C DATE:", ""]),
        encoding="utf-8",
    )
    flog = io.StringIO()
    upsilons = upsilon_dict(readadasdata.read_adf04(filepath, flog, 5000.0, 1, 1)[2])
    assert upsilons == {(0, 1): pytest.approx(0.429)}
    assert "skipped" not in flog.getvalue()


def test_read_adf04_rejects_a_file_that_ends_inside_the_collision_block(tmp_path):
    """A file with no -1 row and no comment line after its collision rows is incomplete."""
    filepath = tmp_path / "27_3.adf04"
    filepath.write_text("".join(read_adf04_sample_lines()[:-2]))
    with pytest.raises(ValueError, match="ends with no -1 row and no comment line"):
        readadasdata.read_adf04(filepath, io.StringIO(), 5010.0, 27, 3)


def test_read_adf04_rejects_a_negative_collision_strength(tmp_path):
    """A negative upsilon is the mark of the writer for a forbidden pair with no value, so a file must not give one."""
    with pytest.raises(ValueError, match="negative effective collision strengths"):
        read_hydrogen_adf04(tmp_path, ["   2   1 6.27+08-4.29-01 5.29-01"])


def test_adas_reader_keeps_one_a_value_for_a_repeated_pair(tmp_path, monkeypatch):
    """ARTIS adds the A values of two rows of one pair, so the reader keeps the first row, as for the upsilons."""
    write_hydrogen_adf04(tmp_path, ["   2   1 6.27+08 4.29-01 5.29-01", "   2   1 6.27+08 4.29-01 5.29-01"])
    monkeypatch.setattr(readadasdata, "adaspath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    result = readadasdata.read_adas_levels_and_transitions(1, 1, flog, phixs_args(electrontemperature=5000.0))
    dftransitions = result[2]
    assert dftransitions.height == 1
    assert any(
        "1 collision rows of 1_1.adf04 repeat the level pair" in line for line in flog.comments["transitiondata"]
    )


@pytest.mark.parametrize(
    ("firstrow", "avalues", "upsilons"),
    [
        # the first row has no A-value, so the pair has no radiative line
        ("   2   1 0.00+00 4.29-01 5.29-01", [], {(0, 1): 0.429}),
        # the first row has asterisks in place of the upsilon, so the pair has no collision strength
        ("   2   1 6.27+08******** 5.29-01", [6.27e8], {}),
    ],
)
def test_adas_reader_takes_the_a_value_and_the_upsilon_of_a_pair_from_one_row(
    tmp_path, monkeypatch, firstrow, avalues, upsilons
):
    """A second row must not give the value that the first row of a level pair lacks."""
    write_hydrogen_adf04(tmp_path, [firstrow, "   2   1 1.00+08 3.00-01 3.00-01"])
    monkeypatch.setattr(readadasdata, "adaspath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": [], "phixsdata": []})
    result = readadasdata.read_adas_levels_and_transitions(1, 1, flog, phixs_args(electrontemperature=5000.0))
    assert result[2]["A"].to_list() == pytest.approx(avalues)
    assert upsilon_dict(result[3]) == pytest.approx(upsilons)


def test_adas_parity_and_valence_n_ignore_an_unclosed_parent_term():
    """The 18 characters of the configuration column can end inside a parent term: '3s23p63d5(4P)4s(3P'."""
    config = "3s23p63d5(4P)4s(3P"
    assert readadasdata.without_unclosed_parent_term(config) == "3s23p63d5(4P)4s"
    assert get_config_parity(readadasdata.without_unclosed_parent_term(config), hasterm=False) == 0
    assert readadasdata.get_level_valence_n(f"{config}_4Pe[3/2]_id=7") == 4


def test_split_orbitals_reads_a_two_digit_n_after_an_occupation():
    """'5s110p1' is 5s1 10p1. The reading 5s11 0p1 gives n = 0, which is not possible."""
    assert get_config_parity("4p65s110p1", hasterm=False) == 1
    assert get_config_parity("4p610s1", hasterm=False) == 0
    assert get_config_parity("4p6 5s1 10p1", hasterm=False) == 1
    # the occupation-1 reading still wins where both readings are possible: 3d1 4s2
    assert get_config_parity("3d14s2", hasterm=False) == 0


@pytest.mark.parametrize(
    ("config", "orbitals", "parity"),
    [
        ("1s1 20p1", ["1s1", "20p1"], 1),
        ("4p6 5s1 25p", ["4p6", "5s1", "25p"], 1),
        ("4p65s120p1", ["4p6", "5s1", "20p1"], 1),
        ("3d520p", ["3d5", "20p"], 1),
        ("3d104s", ["3d10", "4s"], 0),
        ("4s24p", ["4s2", "4p"], 1),
        # 21p1 with no space before it: the split is wrong, so the parity is unknown
        ("4p621p1", ["4p62", "1p1"], None),
        ("4p122p1", ["4p12", "2p1"], None),
    ],
)
def test_split_orbitals_reads_an_n_of_20_or_more(config, orbitals, parity):
    """An n of 20 or more must keep its first digit, and a wrong split must not give a parity."""
    assert interpret_configuration(config, hasterm=False)[0] == orbitals
    assert get_config_parity(config, hasterm=False) == parity


def jplt_lines(
    transitions: list[str],
    *,
    header: tuple[str, ...] = ("# Japan-Lithuania Opacity Database for Kilonova (version 2.1)", "# Se I "),
) -> list[str]:
    """Give the lines of a small JPLT file of Se I, with three levels and the transition rows given."""
    return [
        *header,
        "# 34 1 ",
        f"# 3 {len(transitions)} ",
        "# CLOSED=  1s+  2s+ ",
        "# IP = 9.752 ",
        "# Energy levels ",
        "# num  weight parity      E(eV)      configuration ",
        "      1   5.0  even  0.0000000e+00 {  4s+ 2  4p- 2  4p+ 2 } ",
        "      2   3.0  even  2.3450344e-01 {  4s+ 2  4p- 1  4p+ 3 } ",
        "      3   3.0   odd  3.1167481e-01 {  4s+ 2  4p+ 4 } ",
        "# Transitions ",
        "# num_u   num_l   wavelength(nm)     g_u*A      log(g_l*f)",
        *transitions,
    ]


def test_readtanakajpltdata_stops_for_wavelengths_that_do_not_fit_the_levels(tmp_path, monkeypatch):
    """A transition list that does not use the level numbers of the level list stops the read (As II of grasp_v2.1)."""
    # the right wavelengths are 3977.98 nm (3 -> 1) and 16066.1 nm (3 -> 2)
    rows = [
        "      3       1      5287.000     5.619e+05        -3.037 ",
        "      3       2      2000.000     1.0e+05     -3.0 ",
    ]
    (tmp_path / "34_1.txt").write_text("\n".join(jplt_lines(rows)) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    with pytest.raises(ValueError, match="2 of 2 transitions have a wavelength that does not fit"):
        readtanakajpltdata.read_levels_and_transitions(34, 1, io.StringIO())


def test_readtanakajpltdata_reads_a_file_with_only_a_transition_column_header(tmp_path, monkeypatch):
    """A file with no transition can leave out the optional section title, so one header line is enough."""
    lines = [line for line in jplt_lines([]) if line != "# Transitions "]
    (tmp_path / "34_1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    _, dflevels, dftransitions = readtanakajpltdata.read_levels_and_transitions(34, 1, io.StringIO())
    assert dflevels.height == 3
    assert dftransitions.is_empty()


def test_readtanakajpltdata_writes_each_transition_as_permitted(tmp_path, monkeypatch):
    """The file lists electric dipole transitions only, so a row that breaks a selection rule stays permitted.

    14 GRASP files give some transitions to a level of almost the same energy as the correct level.
    The parity or the J of the named level then does not fit, and the reader reports the count.
    """
    # the weight column is 2J + 1: level 3 gets J = 4, level 1 has J = 2 and level 2 has J = 1.
    # Each row breaks the delta J rule. The first row is weak (A = 6.2e4 s^-1), and the second is strong.
    lines = [
        line.replace("      3   3.0   odd", "      3   9.0   odd")
        for line in jplt_lines(
            [
                "      3       1      3977.982     5.619e+05        -3.037 ",
                "      3       2     16066.11      1.000e+08        -3.037 ",
            ]
        )
    ]
    (tmp_path / "34_1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = io.StringIO()
    _, dflevels, dftransitions = readtanakajpltdata.read_levels_and_transitions(34, 1, flog)
    assert dflevels["j"].to_list() == [2.0, 1.0, 4.0]
    assert dftransitions["forbidden"].to_list() == [False, False]
    assert add_level_ids_forbidden(dflevels, dftransitions)["forbidden"].to_list() == [False, False]
    assert "WARNING: 2 of 2 transitions break the parity rule or the delta J rule" in flog.getvalue()
    assert (
        "For 0 of these transitions, exactly one candidate exists. 0 transitions with more than one candidate"
        " (ambiguous) and 2 transitions with none (unresolved) keep their two levels." in flog.getvalue()
    )
    assert "named upper level" not in flog.getvalue()


def test_readtanakajpltdata_corrects_a_unique_level_assignment(tmp_path, monkeypatch):
    """A row that names a level of almost the same energy as the correct level gets the correct level.

    The numbers are file indices. The file has six rows, and the even ground level 1 has J = 2:
    - 3 -> 1 names an even level. Level 2 is odd, 0.08 cm^-1 below it, and fits the wavelength: a unique correction.
    - 4 -> 1 names an even level. The odd levels 5 and 6 both fit the wavelength: ambiguous.
    - 7 -> 1 names an even level with no other level near it: unresolved. The odd level 9 fits with level 7 in
      place of level 1. It is 48393 cm^-1 from level 1, which is more than the limit.
    - 8 -> 1 obeys the rules.
    - 8 -> 2 names two odd levels. Level 3 is even, 0.08 cm^-1 above level 2, and fits: a new lower level.
    - 10 -> 1 names an even level. Level 8 is the one candidate, but row 8 -> 1 has that pair: no new level.
    """
    lines = [
        "# Japan-Lithuania Opacity Database for Kilonova (version 2.1)",
        "# Gd II ",
        "# 64 2 ",
        "# 10 6 ",
        "#  ",
        "# IP = 12.090 ",
        "# Energy levels ",
        "# num  weight parity      E(eV)           configuration   LS_term",
        "      1   5.0  even  0.0000000e+00          4f7_5d1_6s1    a",
        "      2   5.0   odd  1.0000000e+00          4f7_5d1_6s1    b",
        "      3   3.0  even  1.0000100e+00          4f7_5d1_6s1    c",
        "      4   3.0  even  1.5000000e+00          4f7_5d1_6s1    d",
        "      5   3.0   odd  1.5000020e+00          4f7_5d1_6s1    e",
        "      6   7.0   odd  1.5000040e+00          4f7_5d1_6s1    f",
        "      7   9.0  even  3.0000000e+00          4f7_5d1_6s1    g",
        "      8   5.0   odd  2.0000000e+00          4f7_5d1_6s1    h",
        "      9   9.0   odd  6.0000000e+00          4f7_5d1_6s1    i",
        "     10   3.0  even  2.0000100e+00          4f7_5d1_6s1    j",
        "# Transitions ",
        "# num_u   num_l   wavelength(nm)     g_u*A      log(g_l*f)",
        "      3       1      1239.842     3.000e+06        -3.000 ",
        "      4       1       826.560     3.000e+06        -3.000 ",
        "      7       1       413.281     9.000e+06        -3.000 ",
        "      8       1       619.921     5.000e+06        -3.000 ",
        "      8       2      1239.854     4.000e+06        -3.000 ",
        "     10       1       619.921     6.000e+06        -3.000 ",
    ]
    (tmp_path / "64_2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, dftransitions = readtanakajpltdata.read_levels_and_transitions(64, 2, flog)

    assert dftransitions.select("lowerlevel", "upperlevel").rows() == [(0, 1), (0, 3), (0, 6), (0, 7), (2, 7), (0, 9)]
    # the file gives g_u*A with the weight 3 of the named upper level, and not with the weight 5 of the new level
    assert dftransitions["A"].to_list() == pytest.approx([3e6 / 3, 3e6 / 3, 9e6 / 9, 5e6 / 5, 4e6 / 5, 6e6 / 3])
    assert dftransitions["forbidden"].to_list() == [False] * 6
    comments = "\n".join(flog.comments["transitiondata"])
    assert (
        "5 of 6 transitions name two levels that break the parity rule or the delta J rule of an electric dipole"
        " transition. A candidate is a level within 1 cm^-1 of a named level that gives a pair that obeys the rules"
        " and fits the wavelength. For 2 of these transitions, exactly one candidate exists, at most 0.081 cm^-1 from"
        " the level that it replaces, and the reader takes that level. The first is the transition 3 -> 1 at"
        " 1239.842 nm, which is now 2 -> 1. 1 transition with more than one candidate (ambiguous) and 1 transition"
        " with none (unresolved) keep their two levels." in comments
    )
    assert (
        "The reader divides g_u*A by the weight of the named upper level, also for a transition with a new upper"
        " level." in comments
    )
    assert (
        "For 1 transition, the one candidate gives the level pair of another transition. Such a transition keeps its"
        " two levels, because ARTIS adds the A values of two transitions of one level pair." in comments
    )
    assert "WARNING: 3 of 6 transitions break the parity rule or the delta J rule" in comments
    assert dflevels.height == 10


def test_readtanakajpltdata_corrects_a_level_on_the_other_side_of_its_partner(tmp_path, monkeypatch):
    """A new level can be on the other side of the partner level, and the misfit count uses the new pair.

    The numbers are file indices. Row 2 -> 3 names two odd levels at 4999.9 and 5000.0 cm^-1. Its
    wave number of 0.3 cm^-1 fits the pair of level 3 and the even level 4 at 5000.3 cm^-1. Level 4
    is 0.4 cm^-1 from level 2.

    Two rows name one level two times. No level near level 1 fits row 1 -> 1, so the reader drops
    it. Level 5 is 0.2 cm^-1 below level 6 and fits row 6 -> 6. A keeps the weight 7 of level 6.

    The energy differences are larger than the wave numbers by the factor 1 + 5.5e-6. The 300 rows
    to the ground level obey the rules and give that factor. Row 307 -> 1 fits level 308 only with
    the factor. The 300 rows also keep the three rows that do not fit below the stop limit of 1%.
    """
    factor = 1 + 5.5e-6
    energies_percm = [0.0, 4999.9, 5000.0, 5000.3, 7000.0, 7000.2] + [10000.0 + 30.0 * k for k in range(300)]
    energies_percm += [40000.0 * factor + 0.1, 40000.0 * factor]
    weights = [5.0] * 5 + [7.0] + [5.0] * 302
    parities = ["even", "odd", "odd", "even", "odd", "even"] + ["odd"] * 300 + ["even", "odd"]
    rows = [(2, 3, 1e7 / 0.3), (1, 1, 1e7), (6, 6, 1e7 / 0.2), (307, 1, 250.0)]
    rows += [(num, 1, 1e7 * factor / energies_percm[num - 1]) for num in range(7, 307)]
    lines = [
        "# Japan-Lithuania Opacity Database for Kilonova (version 2.1)",
        "# Gd II ",
        "# 64 2 ",
        f"# {len(energies_percm)} {len(rows)} ",
        "#  ",
        "# IP = 12.090 ",
        "# Energy levels ",
        "# num  weight parity      E(eV)           configuration   LS_term",
        *(
            f"{num:7d}{weight:6.1f}{parity:>6}  {energy * hc_in_ev_cm:.7e}          4f7_5d1_6s1    a"
            for num, (energy, weight, parity) in enumerate(zip(energies_percm, weights, parities, strict=True), start=1)
        ),
        "# Transitions ",
        "# num_u   num_l   wavelength(nm)     g_u*A      log(g_l*f)",
        *(f"{upper:7d}{lower:8d}{wavelength:16.3f}     1.000e+06        -3.000 " for upper, lower, wavelength in rows),
    ]
    (tmp_path / "64_2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, dftransitions = readtanakajpltdata.read_levels_and_transitions(64, 2, flog)

    assert dftransitions.height == 303
    assert dftransitions.select("lowerlevel", "upperlevel").rows()[:3] == [(2, 3), (4, 5), (0, 307)]
    assert dftransitions["A"][1] == pytest.approx(1e6 / 7)
    comments = "\n".join(flog.comments["transitiondata"])
    assert (
        "4 of 304 transitions name two levels that break the parity rule or the delta J rule of an electric dipole"
        " transition. A candidate is a level within 1 cm^-1 of a named level that gives a pair that obeys the rules"
        " and fits the wavelength. For 3 of these transitions, exactly one candidate exists, at most 0.400 cm^-1 from"
        " the level that it replaces, and the reader takes that level. The first is the transition 2 -> 3 at"
        " 33333333.333 nm, which is now 4 -> 3. 0 transitions with more than one candidate (ambiguous) and"
        " 0 transitions with none (unresolved) keep their two levels. Of the transitions that name one level two"
        " times, the reader drops 1, because they get no new level." in comments
    )
    assert "WARNING: The reader dropped the transitions whose upper level and lower level are the same." in comments
    assert "away from the energy difference" not in comments
    assert "break the parity rule or the delta J rule of an electric dipole transition. The file" not in comments


def test_readtanakajpltdata_stops_at_a_wavelength_of_zero(tmp_path, monkeypatch):
    """A wavelength of zero gives no wave number, so the reader stops."""
    rows = ["      3       1         0.000     5.619e+05        -3.037 "]
    (tmp_path / "34_1.txt").write_text("\n".join(jplt_lines(rows)) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    with pytest.raises(ValueError, match="a wavelength that is not a positive finite number"):
        readtanakajpltdata.read_levels_and_transitions(34, 1, io.StringIO())


@pytest.mark.parametrize(
    ("parity_a", "j_a", "parity_b", "j_b", "expected"),
    [(0, 1.0, 1, 2.0, True), (0, 1.0, 0, 2.0, False), (0, 1.0, 1, 3.0, False), (0, 0.0, 1, 0.0, False)],
)
def test_satisfies_e1_rules_takes_python_numbers(parity_a, j_a, parity_b, j_b, expected):
    """The rule function gives a bool also for Python numbers, for which ~True is -2."""
    assert readtanakajpltdata.satisfies_e1_rules(parity_a, j_a, parity_b, j_b) is expected


@pytest.mark.parametrize(
    ("atomic_number", "counts"),
    [(64, (54377, 1383763, 53712, 78, 583, 4, 8)), (60, (51911, 2927978, 51618, 83, 210, 0, 3))],
)
def test_readtanakajpltdata_corrects_the_level_assignments_of_gd2_and_nd2(atomic_number, counts, monkeypatch):
    """The full Gd II and Nd II files: the count of rows that break a rule, and the counts of each result."""
    datapath = PYDIR.parent / "atomic-data-tanaka-jplt" / "data_v2.1"
    if find_file_check_extension(datapath / f"{atomic_number}_2.txt") is None:
        pytest.skip("the JPLT data_v2.1 files are not present")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", datapath)
    nbreaks, ntransitions, ncorrected, nambiguous, nunresolved, npairhasrow, nmisfit = counts
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    with contextlib.redirect_stdout(io.StringIO()):
        _, dflevels, dftransitions = readtanakajpltdata.read_levels_and_transitions(atomic_number, 2, flog)
    comments = "\n".join(flog.comments["transitiondata"])
    assert f"{nbreaks} of {ntransitions} transitions name two levels that break the parity rule" in comments
    assert f"For {ncorrected} of these transitions, exactly one candidate exists, at most" in comments
    assert (
        f"{nambiguous} transitions with more than one candidate (ambiguous) and {nunresolved} transitions with none"
        " (unresolved) keep their two levels." in comments
    )
    assert f"WARNING: {nmisfit} of {ntransitions} transitions have a wavelength more than 1% away" in comments
    parity = dflevels["parity"].to_numpy()
    jvalues = dflevels["j"].to_numpy()
    lower = dftransitions["lowerlevel"].to_numpy()
    upper = dftransitions["upperlevel"].to_numpy()
    obeys = readtanakajpltdata.satisfies_e1_rules(parity[lower], jvalues[lower], parity[upper], jvalues[upper])
    nremaining = nambiguous + nunresolved + npairhasrow
    assert int((~obeys).sum()) == nbreaks - ncorrected == nremaining
    assert f"WARNING: {nremaining} of {ntransitions} transitions break the parity rule" in comments
    if npairhasrow:
        assert f"For {npairhasrow} transitions, the one candidate gives the level pair of another" in comments
    else:
        assert "the level pair of another transition" not in comments
    if atomic_number == 64:
        # the comment block gives file indices, and parity takes level ids, which are one less
        assert "The first is the transition 2884 -> 4 at 136.866 nm, which is now 2883 -> 4." in comments
        assert (parity[3], parity[2883], parity[2882]) == (1, 1, 0)


def test_readtanakajpltdata_drops_a_repeated_transition_row(tmp_path, monkeypatch):
    """A row that repeats the levels, the wavelength and g_u*A is one line two times, which ARTIS would add."""
    row = "      3       1      3977.982     5.619e+05        -3.037 "
    (tmp_path / "34_1.txt").write_text("\n".join(jplt_lines([row, row])) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    _, _, dftransitions = readtanakajpltdata.read_levels_and_transitions(34, 1, flog)
    assert dftransitions.height == 1
    assert any("gives 1 transition rows two times" in line for line in flog.comments["transitiondata"])


def test_readtanakajpltdata_keeps_a_paper_line_that_ends_with_the_ion_name(tmp_path, monkeypatch):
    """63_2.txt and 66_2.txt write the paper and the ion name on one line, and the paper must stay in the comment."""
    header = (
        "# Japan-Lithuania Opacity Database for Kilonova (version 2.1)",
        "# L. Radziute et al., ApJS 248 (2020) 17.# Se I",
    )
    row = "      3       1      3977.982     5.619e+05        -3.037 "
    (tmp_path / "34_1.txt").write_text("\n".join(jplt_lines([row], header=header)) + "\n", encoding="utf-8")
    monkeypatch.setattr(readtanakajpltdata, "jpltpath", tmp_path)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    readtanakajpltdata.read_levels_and_transitions(34, 1, flog)
    assert "L. Radziute et al., ApJS 248 (2020) 17." in flog.comments["adata"]


def test_readboyledata_drops_a_line_that_the_table_gives_two_times(monkeypatch):
    """The AOIFE table gives two He I lines two times. ARTIS adds the A values of two rows, so one row must go."""
    from artisatomic import readboyledata

    table = pl.DataFrame(
        {
            "line_id": [566306, 566307, 566308, 566309],
            "wavelength": [8866.82, 20586.9, 8866.82, 20586.9],
            "atomic_number": [2] * 4,
            "ion_number": [0] * 4,
            "level_number_lower": [1.0, 2.0, 1.0, 2.0],
            "level_number_upper": [4.0, 4.0, 4.0, 4.0],
            "A_ul": [1.55, 1.9746e6, 1.55, 1.9746e6],
        }
    )
    monkeypatch.setattr(readboyledata, "read_aoife_table", lambda _name: table)
    flog = IonLog(io.StringIO(), {"adata": [], "transitiondata": []})
    dftransitions = readboyledata.read_lines_data(2, 1, {1: 1, 2: 2, 4: 4}, flog)
    assert dftransitions["A"].to_list() == [1.55, 1.9746e6]
    assert "gives 2 lines two times" in flog.comments["transitiondata"][0]


def test_readdreamdata_rejects_a_level_key_that_is_nan():
    """Polars takes NaN as equal to NaN in unique() and joins, so a NaN g would give a level with g = NaN."""
    from artisatomic import readdreamdata

    dflines = pl.DataFrame(
        {
            "Lower_Level": [0.0],
            "Lower_Type": ["(e)"],
            "Lower_g": [9.0],
            "Upper_Level": [20000.0],
            "Upper_Type": ["(o)"],
            "Upper_g": [float("nan")],
        }
    )
    with pytest.raises(ValueError, match="Upper level with no value of g"):
        readdreamdata.level_frame(dflines)


def test_readmonsdata_rejects_a_value_that_is_not_finite(tmp_path, monkeypatch):
    """Polars casts the text NaN to a float with no error, and a NaN energy passed the match tolerance."""
    with zipfile.ZipFile(tmp_path / "levels.zip", "w") as archive:
        archive.writestr("member.txt", " 0.000, 1.5\n NaN, 2.5\n")
    monkeypatch.setattr(readmonsdata, "datafilepath", tmp_path)
    with pytest.raises(ValueError, match="not a finite number"):
        readmonsdata.read_csv_columns("levels.zip", "member.txt", 2)


def test_readfacdata_puts_the_e0_level_first_among_the_lowest_levels(tmp_path):
    """Dy III gives Ilev 0 and Ilev 62 at 0.0. The header line E0 names the ground level, and it becomes level id 0."""

    def levelrow(ilev: str, energy: str, parity: str, twoj: str, config: str) -> str:
        chars = [" "] * 125
        for text, start, end in ((ilev, 0, 7), (energy, 14, 30), (parity, 30, 31), (twoj, 38, 43), (config, 76, 125)):
            chars[start:end] = list(f"{text:>{end - start}}")
        return "".join(chars).rstrip()

    header = fac_levels_header("FAC", 3)
    header[7] = "E0\t= 1, -3.30187428E+05"
    lines = [
        *header,
        levelrow("0", "0.0000000000E+00", "0", "12", "4f8"),
        levelrow("1", "0.0000000000E+00", "0", "16", "4f8.6p2"),
        levelrow("2", "5.0000000000E+00", "1", "4", "4f7.5d1"),
        "",
    ]
    (tmp_path / "dy.lev.asc").write_text("\n".join(lines) + "\n")
    energy_levels, levelid_of_fileindex = readfacdata.read_levels_data(readfacdata.GetLevels(tmp_path / "dy.lev.asc"))
    assert levelid_of_fileindex == {1: 0, 0: 1, 2: 2}
    assert energy_levels[0].g == 17


def test_readfloers25data_stops_for_a_table_with_fewer_rows_than_its_header_declares(tmp_path):
    """A file that a download or a copy cut between two rows stops the read."""
    from artisatomic import readfloers25data

    filepath = tmp_path / "57LaII_levels_calib.txt"
    filepath.write_text("Energy levels of La II\nNumber of levels: 3\n--\n--\n--\n Index Energy\n 0 0.0\n 1 100.0\n")
    with pytest.raises(ValueError, match="declares Number of levels = 3 but holds 2 rows"):
        readfloers25data.read_dashed_table(filepath, usecols=["Index", "Energy"])


def test_floers25_withforbidden_source_line_in_the_test_mode(monkeypatch):
    """In the test mode the withforbidden handler reads the public test sample, so its source line must not say private."""
    from artisatomic import readfloers25data

    monkeypatch.setattr(readfloers25data, "TESTMODE", True)
    assert "not public" not in readfloers25data.description_calibrated_withforbidden(70, 2)
    monkeypatch.setattr(readfloers25data, "TESTMODE", False)
    assert "It is not public" in readfloers25data.description_calibrated_withforbidden(70, 2)


def test_readfacdata_sorts_levels_that_the_file_gives_out_of_energy_order(tmp_path):
    """The level ids follow the energies, and a transition finds its levels through the map of the file indices."""
    write_fac_fixture(tmp_path)
    levels = readfacdata.GetLevels(tmp_path / "fac.lev.asc").reverse()
    _, levelid_of_fileindex = readfacdata.read_levels_data(levels)
    # Ilev 1 and 2 have one energy, and the stable sort keeps the order of the rows (here reversed)
    assert levelid_of_fileindex == {0: 0, 2: 1, 1: 2}


def test_readdreamdata_level_frame_sorts_by_energy():
    """A line can name a lower level that is below a level that an earlier line names, and the ids follow the energy."""
    from artisatomic import readdreamdata

    dflines = pl.DataFrame(
        {
            "Lower_Level": [500.0, 0.0],
            "Lower_Type": ["(o)", "(e)"],
            "Lower_g": [3.0, 9.0],
            "Upper_Level": [20000.0, 500.0],
            "Upper_Type": ["(e)", "(o)"],
            "Upper_g": [1.0, 3.0],
        }
    )
    dflevels = readdreamdata.level_frame(dflines)
    assert dflevels["Level"].cast(pl.Float64).to_list() == [0.0, 500.0, 20000.0]


def test_hillier_ions_data_names_files_that_exist():
    """Each folder and each file that ions_data names exists in the CMFGEN data set."""
    cmfgen_corpus_or_skip()
    for (atomic_number, ion_stage), ionfiles in readhillierdata.ions_data.items():
        if not ionfiles.folder:
            continue  # a bare nucleus (H II, He III) has no file
        folder = Path(readhillierdata.hillier_ion_folder(atomic_number, ion_stage)) / ionfiles.folder
        assert folder.is_dir(), folder
        names = [ionfiles.levelstransitionsfilename, *ionfiles.photfilenames]
        if ionfiles.coldatafilename:
            names.append(ionfiles.coldatafilename)
        for name in names:
            assert find_file_check_extension_or_raise(folder / name)


def test_rename_old_data_directory_gives_a_warning_when_the_move_fails(tmp_path, monkeypatch, capsys):
    """A failure of the move does not stop the run, because the conversion can continue without the old folder."""
    old, new = tmp_path / "atomic-data-qub", tmp_path / "atomic-data-adas"
    old.mkdir()

    def fail(_oldpath, _newpath):
        msg = "a read-only folder"
        raise OSError(msg)

    monkeypatch.setattr(readadasdata, "_move_old_data_directory", fail)
    readadasdata.rename_old_data_directory(old, new)
    assert "WARNING: could not move the files of" in capsys.readouterr().out


def test_output_folder_lock_continues_when_the_file_system_gives_no_lock(tmp_path, monkeypatch, capsys):
    """Lustre with noflock and NFS with no lock daemon refuse flock(), and the run must not fail after its work."""
    import errno

    fcntl = pytest.importorskip("fcntl")
    from artisatomic import cli

    def refuse(_fd, _operation):
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", refuse)
    with cli.output_folder_lock(tmp_path):
        pass
    assert "gives no lock" in capsys.readouterr().out


def test_stop_signals_raise_system_exit():
    """SIGTERM inside the block becomes SystemExit, so the cleanup of a failed run runs, and the old handler comes back."""
    import os
    import signal

    from artisatomic import cli

    if not hasattr(signal, "SIGTERM") or not hasattr(os, "kill"):
        pytest.skip("no SIGTERM here")
    before = signal.getsignal(signal.SIGTERM)
    with cli.stop_signals_as_exit(), pytest.raises(SystemExit):
        os.kill(os.getpid(), signal.SIGTERM)
    assert signal.getsignal(signal.SIGTERM) == before


def test_remove_stale_work_folders(tmp_path, capsys):
    """A work folder of a process that no longer exists goes. The folder of a live run and an old name stay.

    A folder with earlier output files stays, because it can hold the only copy.
    """
    import os
    import socket

    from artisatomic import cli

    hostname = socket.gethostname()
    live = tmp_path / f"{cli.workfolder_prefix}{os.getpid()}@{hostname}@abc_1"
    # a process id far above any real one
    stale = tmp_path / f"{cli.workfolder_prefix}999999999@{hostname}@def_2"
    oldname = tmp_path / f"{cli.workfolder_prefix}pb449vi5"
    earlier = tmp_path / f"{cli.earlierfolder_prefix}ghi_3"
    for folder in (live, stale, oldname, earlier):
        folder.mkdir()
    (earlier / "adata.txt").write_text("the output of an earlier run\n", encoding="utf-8")
    cli.remove_stale_work_folders(tmp_path)
    assert live.is_dir()
    assert not stale.exists()
    assert oldname.is_dir()
    assert (earlier / "adata.txt").is_file()
    output = capsys.readouterr().out
    assert "Remove it if no run uses it" in output
    assert f"WARNING: {earlier} holds output files that a later run replaced" in output


def test_parse_ion_handlers_rejects_a_bad_atomic_number_or_ion_stage():
    """A JSON true is an int in Python, and int() cut 2.7 to 2, so the parser checks the types and the ranges."""
    from artisatomic.ionhandlers import parse_ion_handlers

    assert parse_ion_handlers([[26, [[2, "cmfgen"]]]]) == [(26, [(2, "cmfgen")])]
    for loaded, message in (
        ([[26, [[0, "cmfgen"]]]], "is not a whole number from 1 to 27"),
        ([[26, [[2.7, "cmfgen"]]]], "is not a whole number from 1 to 27"),
        ([[26, [[True, "cmfgen"]]]], "is not a whole number from 1 to 27"),
        ([[2, [[4, "cmfgen"]]]], "is not a whole number from 1 to 3"),
        ([[0, [[1, "cmfgen"]]]], "The atomic number 0"),
        ([[26.9, [[1, "cmfgen"]]]], "The atomic number 26.9"),
    ):
        with pytest.raises(ValueError, match=message):
            parse_ion_handlers(loaded)
    with pytest.raises(TypeError, match=r"is not an \[atomic_number, \[ions\]\] pair"):
        parse_ion_handlers([[26]])


def test_read_nahar_rrcfile_rejects_a_file_with_no_rows(tmp_path):
    """ARTIS stops for an ion block with no temperature, so a Nahar file with a header and no row stops here."""
    from artisatomic import makerecombratefile

    filepath = tmp_path / "fe2.rrc.ls.txt"
    filepath.write_text("TOTAL RECOMBINATION RATE\n\n\n  log(T)  RRC(low n)  RRC(total)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has a header row and no data rows"):
        makerecombratefile.read_nahar_rrcfile(filepath)


def test_hdf5_to_parquet_attribute_text_escapes_a_byte_that_is_not_utf8():
    """h5py gives such a byte of a variable-length string as a lone surrogate, which write_parquet() cannot take."""
    pytest.importorskip("h5py")
    text = hdf5_to_parquet.attribute_text("abc\udcff", None)
    assert text == "abc\\xff"
    assert hdf5_to_parquet.attribute_text("Å", None) == "Å"
    # the metadata of a Parquet file takes the text
    pl.DataFrame({"x": [1]}).write_parquet(io.BytesIO(), metadata={"units": text})


def test_write_transition_data_gives_the_same_bytes_in_the_pool(monkeypatch):
    """The chunks of the process pool must give the same lines as one format in this process."""
    from artisatomic import output

    rng = np.random.default_rng(7)
    nrows = 1000
    lower = rng.integers(0, 50, nrows)
    dftransitions = pl.DataFrame(
        {
            "lowerlevel": lower,
            "upperlevel": lower + rng.integers(1, 50, nrows),
            "A": 10.0 ** rng.uniform(-3, 9, nrows),
            "coll_str": np.where(rng.random(nrows) < 0.5, -1.0, rng.uniform(0.0, 5.0, nrows)),
            "forbidden": rng.integers(0, 2, nrows).astype(bool),
        }
    )
    texts = []
    for rowsforpool in (10**9, 1):
        monkeypatch.setattr(output, "transition_rows_for_the_pool", rowsforpool)
        ftransitiondata = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()):
            output.write_transition_data(ftransitiondata, 26, 2, dftransitions, io.StringIO())
        texts.append(ftransitiondata.getvalue())
    assert texts[0] == texts[1]
    assert texts[0].count("\n") > nrows


@pytest.mark.parametrize("interpolation", ["linear", "classic"])
def test_reduce_phixs_tables_with_a_large_finite_temperature(interpolation):
    """A finite temperature must not divide by an underflowed moment in an unused branch."""
    table = np.array([[1.0, 2.5], [5.0, 2.5]])
    result = reduce_phixs_tables_worker(10**80, output_xgrid(100, 0.03), table, interpolation=interpolation)
    assert result == pytest.approx(np.full(100, 2.5), rel=1e-12)
