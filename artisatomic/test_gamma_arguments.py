"""Check the gamma command: its arguments, its decay tables and its use of the NuDat responses, with no network."""

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from artisatomic import download_gammaspec_betaminus_alpha as gamma


@pytest.mark.parametrize(("argument", "status"), [("--help", 0), ("--unknown", 2)])
def test_arguments_stop_before_conversion(monkeypatch, capsys, argument, status):
    """Help and invalid arguments must leave the data and output files unchanged."""

    def fail_operation(*_args: object, **_kwargs: object):
        msg = "The argument check must precede conversion."
        raise AssertionError(msg)

    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles", argument])
    monkeypatch.setattr(Path, "mkdir", fail_operation)
    monkeypatch.setattr(gamma.at, "get_path", fail_operation)
    monkeypatch.setattr(gamma.requests, "Session", fail_operation)
    with pytest.raises(SystemExit) as error:
        gamma.main()
    assert error.value.code == status
    captured = capsys.readouterr()
    assert "usage:" in captured.out + captured.err


def test_tab_completion_stops_before_conversion(monkeypatch):
    """A shell completion starts the command with no arguments, so it must end before the download."""

    class CompletionError(Exception):
        """The command got to the completion."""

    def complete(_parser: object):
        raise CompletionError

    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles"])
    monkeypatch.setattr(gamma.argcomplete, "autocomplete", complete)
    monkeypatch.setattr(gamma.requests, "Session", stop_at_request)
    with pytest.raises(CompletionError):
        gamma.main()


def write_decay_tables(folder: Path, duplicated: str) -> None:
    """Write the two decay tables into the folder, with two rows for one nuclide in the duplicated table."""
    rows = {"betaminusdecays.txt": "44 21 1.0 0.5 0.3 0.2 100.0\n", "alphadecays.txt": "210 84 1 0 2.0 5 0 5 0 0\n"}
    rows[duplicated] *= 2
    for filename, text in rows.items():
        (folder / filename).write_text(text, encoding="utf-8")


class NetworkRequestError(Exception):
    """The command got to its first network request."""


def stop_at_request(*_args: object, **_kwargs: object):
    """Stand in for requests.Session."""
    raise NetworkRequestError


def test_a_nuclide_with_two_beta_minus_rows_stops_the_command(monkeypatch, tmp_path):
    """A beta-minus table with two rows for one nuclide stops the command before a network request."""
    write_decay_tables(tmp_path, "betaminusdecays.txt")
    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles"])
    monkeypatch.setattr(gamma, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(gamma.at, "get_path", lambda _name: tmp_path)
    monkeypatch.setattr(gamma.requests, "Session", stop_at_request)
    with pytest.raises(ValueError, match="The beta minus table holds a nuclide more than one time"):
        gamma.main()


def test_a_nuclide_with_two_alpha_rows_does_not_stop_the_command(monkeypatch, tmp_path):
    """An alpha table with two rows for one nuclide lets the command continue to the network request."""
    write_decay_tables(tmp_path, "alphadecays.txt")
    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles"])
    monkeypatch.setattr(gamma, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(gamma.at, "get_path", lambda _name: tmp_path)
    monkeypatch.setattr(gamma.requests, "Session", stop_at_request)
    with pytest.raises(NetworkRequestError):
        gamma.main()


def nudat_row(parent_elevel: str, radiation: str, energy_kev: str, intensity: str) -> str:
    """Give one row of a NuDat decay table of Sc-44, with the fields in the order of the header.

    NuDat pads each field with spaces to the width of its column, so a blank field holds spaces.
    """
    fields = ["44", "Sc", "21", "23", parent_elevel, "", "2+", "EC", "3.97 H 4", "14292.0", "44Ca", radiation, ""]
    fields += [energy_kev, "", "", "", intensity, "", "", ""]
    widths = [len(columnname) for columnname in gamma.nudat_header.split("\t")]
    return "\t".join(field.ljust(width) for field, width in zip(fields, widths, strict=True))


def nudat_response(rows: list[str], *, complete: bool = True) -> str:
    """Give the text of a NuDat response with these rows. A response that is not complete has no </pre>."""
    table = "\n".join([gamma.nudat_header, *rows])
    return f"<html><body><pre>\n{table}\n" + ("</pre></body></html>\n" if complete else "")


def run_with_responses(monkeypatch, tmp_path: Path, sc44_response: str) -> Path:
    """Run the command with a stand-in for the network, and give the path of the Sc-44 spectrum.

    The decay tables hold only Sc-44, which is also the nuclide with hard-coded decay data in ARTIS.
    """
    (tmp_path / "betaminusdecays.txt").write_text("44 21 1.0 0.5 0.3 0.2 100.0\n", encoding="utf-8")
    (tmp_path / "alphadecays.txt").write_text("44 21 1 0 2.0 5 0 5 0 0\n", encoding="utf-8")

    def get(url: str, **_kwargs: object) -> contextlib.AbstractContextManager[SimpleNamespace]:
        assert "nuc=sc44&" in url
        return contextlib.nullcontext(SimpleNamespace(text=sc44_response, raise_for_status=lambda: None))

    def session() -> contextlib.AbstractContextManager[SimpleNamespace]:
        return contextlib.nullcontext(SimpleNamespace(mount=lambda *_args: None, get=get))

    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles"])
    monkeypatch.setattr(gamma, "PYDIR", tmp_path / "artisatomic")
    monkeypatch.setattr(gamma.at, "get_path", lambda _name: tmp_path)
    monkeypatch.setattr(gamma.requests, "Session", session)
    spectrumpath = tmp_path / "artis_files" / "data" / "gamma_sc44.txt"
    spectrumpath.parent.mkdir(parents=True)
    spectrumpath.write_text("the spectrum of an earlier run\n", encoding="utf-8")
    return spectrumpath


sc44_rows = [nudat_row("0.0", "G", "1157.020", "99.9"), nudat_row("0.0", "G", "1499.46", "0.908")]


def test_a_complete_ground_level_table_replaces_the_spectrum(monkeypatch, tmp_path, capsys):
    """A complete table with a ground level gives the gamma lines in MeV, sorted by energy.

    The decay table of the test gives 0.5 MeV, and the lines give 1.17 MeV. The run reports the nuclide
    at its end and does not stop.
    """
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(list(reversed(sc44_rows))))
    gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "2\n1.157  0.9990\n1.499  0.0091\n"
    assert capsys.readouterr().out.endswith("from the gamma energy of the decay file for 1 nuclides: sc44\n")


def test_a_gamma_energy_near_the_value_of_the_decay_file_gives_no_warning(monkeypatch, tmp_path, capsys):
    """A difference below 10 % is not in the report at the end of the run."""
    run_with_responses(monkeypatch, tmp_path, nudat_response(sc44_rows))
    (tmp_path / "betaminusdecays.txt").write_text("44 21 1.0 1.17 0.3 0.2 100.0\n", encoding="utf-8")
    gamma.main()
    assert "differs by more than 10 %" not in capsys.readouterr().out


def test_the_decay_tables_come_from_the_folder_of_the_option(monkeypatch, tmp_path):
    """The decay files of ARTIS can hold more nuclides than the files of artistools, so an option gives their folder."""
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(sc44_rows))
    monkeypatch.setattr("sys.argv", ["makeartisgammaspecfiles", "--decaydatafolder", str(tmp_path)])
    monkeypatch.setattr(gamma.at, "get_path", lambda _name: tmp_path / "a folder with no decay file")
    gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "2\n1.157  0.9990\n1.499  0.0091\n"


def test_a_truncated_table_keeps_the_earlier_spectrum(monkeypatch, tmp_path):
    """A response that stops after one complete row must not give a spectrum of one line."""
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(sc44_rows[:1], complete=False))
    with pytest.raises(SystemExit, match="NuDat returned an incomplete table for 1 nuclides: sc44"):
        gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "the spectrum of an earlier run\n"


def test_an_unknown_parent_level_is_not_the_ground_level(monkeypatch, tmp_path):
    """A parent level of asterisks is unknown. Its lines must not replace the spectrum of the ground level."""
    rows = [nudat_row("**********", "G", "271.24", "86.7")]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    with pytest.raises(SystemExit, match="The NuDat table of 1 nuclides has no ground level: sc44"):
        gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "the spectrum of an earlier run\n"


def test_a_line_of_an_unknown_parent_level_stays_out_of_the_ground_level_spectrum(monkeypatch, tmp_path):
    """The ground level keeps its own lines when the table also has a level with no known energy."""
    rows = [*sc44_rows, nudat_row("**********", "G", "271.24", "86.7")]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "2\n1.157  0.9990\n1.499  0.0091\n"


@pytest.mark.parametrize("novalue", ["**********", ""])
@pytest.mark.parametrize("field", ["energy", "intensity"])
def test_a_ground_level_gamma_line_with_no_value_keeps_the_earlier_spectrum(monkeypatch, tmp_path, field, novalue):
    """A gamma line with no energy or no intensity must stop the nuclide.

    The spectrum would otherwise lack a part of the gamma energy, and no message would show that.
    A field with no value is blank, or it holds asterisks.
    """
    energy_kev, intensity = (novalue, "5.0") if field == "energy" else ("2656.5", novalue)
    rows = [*sc44_rows, nudat_row("0.0", "G", energy_kev, intensity)]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    message = "A gamma line of the ground level has no energy or no intensity for 1 nuclides: sc44"
    with pytest.raises(SystemExit, match=message):
        gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "the spectrum of an earlier run\n"


def test_a_ground_level_with_no_intensity_on_each_gamma_line_keeps_the_earlier_spectrum(monkeypatch, tmp_path):
    """If no gamma line of the ground level has an intensity, the run must not delete the earlier spectrum."""
    rows = [nudat_row("0.0", "G", "1157.020", "**********"), nudat_row("0.0", "G", "1499.46", "")]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    with pytest.raises(SystemExit, match="has no energy or no intensity for 1 nuclides: sc44"):
        gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "the spectrum of an earlier run\n"


def test_a_line_of_a_different_radiation_with_no_value_does_not_stop_the_nuclide(monkeypatch, tmp_path):
    """Only the gamma lines of the ground level go into the spectrum, so only they need each value."""
    rows = [*sc44_rows, nudat_row("0.0", "B+", "", "**********"), nudat_row("271.24", "G", "", "")]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "2\n1.157  0.9990\n1.499  0.0091\n"


def test_a_blank_parent_level_is_not_the_ground_level(monkeypatch, tmp_path):
    """A blank parent level is unknown, the same as a parent level of asterisks."""
    rows = [nudat_row("", "G", "271.24", "86.7")]
    spectrumpath = run_with_responses(monkeypatch, tmp_path, nudat_response(rows))
    with pytest.raises(SystemExit, match="The NuDat table of 1 nuclides has no ground level: sc44"):
        gamma.main()
    assert spectrumpath.read_text(encoding="utf-8") == "the spectrum of an earlier run\n"
