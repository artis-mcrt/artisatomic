"""Check selections that contain elements with no ions."""

import json

import pytest

from artisatomic import cli
from artisatomic import readadasdata


@pytest.mark.parametrize("selection", [[], [[26, []]], [[26, []], [27, []]]])
def test_reject_selection_without_ions(tmp_path, monkeypatch, capsys, selection):
    """The command rejects a selection with no ion before it creates the output folder, with one line and status 2."""
    monkeypatch.chdir(tmp_path)
    # main() moves the files of atomic-data-qub of the repository, which a test must not do
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    (tmp_path / "artisatomicionhandlers.json").write_text(json.dumps(selection), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "No ions selected" in capsys.readouterr().err
    assert not (tmp_path / "artis_files").exists()


def test_report_a_file_at_the_output_folder_path_with_no_traceback(tmp_path, monkeypatch, capsys):
    """A file with the name of the output folder is an error of the input, as a bad option is."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    (tmp_path / "artisatomicionhandlers.json").write_text(json.dumps([[34, [[5, "gsnist"]]]]), encoding="utf-8")
    (tmp_path / "artis_files").write_text("", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "--nophixs"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "artis_files" in capsys.readouterr().err


def test_report_an_output_folder_with_no_write_permission_with_no_traceback(tmp_path, monkeypatch, capsys):
    """The work folder is the first item that the run writes into an output folder that exists."""

    def mkdtemp(**_kwargs: object) -> str:
        msg = "Permission denied: artis_files"
        raise PermissionError(msg)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    (tmp_path / "artisatomicionhandlers.json").write_text(json.dumps([[34, [[5, "gsnist"]]]]), encoding="utf-8")
    monkeypatch.setattr(cli.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "--nophixs"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "Permission denied: artis_files" in capsys.readouterr().err


def test_keep_empty_element_beside_selected_ion(tmp_path, monkeypatch):
    """An element with no ion stays valid if a different element has an ion."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readadasdata, "rename_old_adas_directory", lambda: None)
    (tmp_path / "artisatomicionhandlers.json").write_text(
        json.dumps([[26, []], [34, [[5, "gsnist"]]]]), encoding="utf-8"
    )
    monkeypatch.setattr("sys.argv", ["makeartisatomicfiles", "--nophixs"])
    cli.main()
    rows = (tmp_path / "artis_files" / "compositiondata.txt").read_text(encoding="utf-8").splitlines()
    assert rows[3].split()[:4] == ["26", "0", "0", "0"]
    assert rows[4].split()[:4] == ["34", "1", "5", "5"]
