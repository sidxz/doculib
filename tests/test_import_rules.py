"""Every library module sits under both import rules in .importlinter, so a module added later
cannot import the web layer or the tools without the rules noticing."""

import configparser
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_module_is_under_the_import_rules():
    rules = configparser.ConfigParser()
    rules.read(ROOT / ".importlinter")
    library = {f"doculib.{p.stem}" for p in (ROOT / "src/doculib").glob("*.py")} - {
        "doculib.__init__"
    }
    tools_rule = set(rules["importlinter:contract:tools-stand-alone"]["source_modules"].split())
    web_rule = set(rules["importlinter:contract:library-has-no-web"]["source_modules"].split())
    assert tools_rule == library | {"doculib.web"}
    assert web_rule == library
