import pytest

from doculib import cli


def test_only_serve_is_left(capsys):
    for argv in (
        ["search", "dnaN"],
        ["support", "a claim"],
        ["summarize", "a claim"],
        ["paper", "PMC1"],
    ):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert cli.parser().parse_args(["serve"]).run is cli.serve
