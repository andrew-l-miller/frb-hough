import sys

from frb_hough import cli


def test_cli_uses_supplied_data_directory(monkeypatch, tmp_path):
    seen = {}

    def catalogue(data_dir, paper_table, output, max_offset_s):
        seen["data_dir"] = data_dir

    monkeypatch.setattr(cli, "build_catalogue", catalogue)
    monkeypatch.setattr(sys, "argv", ["frb-hough", "--data-dir", str(tmp_path),
                                      "--output-dir", str(tmp_path/"results"), "--catalogue-only"])
    cli.main()
    assert seen["data_dir"] == tmp_path


def test_catalogue_packaged():
    from importlib.resources import files
    from pathlib import Path

    resource = files("frb_hough").joinpath("paper_table2.csv")
    assert resource.read_bytes() == (Path(__file__).parents[1] / "paper_table2.csv").read_bytes()
