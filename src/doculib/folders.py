"""Sentence splitting, and each paper as a folder: meta.json, content.lines, sections.json."""

import json
import re
import shutil
from pathlib import Path

from doculib.config import PAPERS, editions_for
from doculib.jats import Block

_ABBR = {"fig", "figs", "al", "vs", "ca", "cf", "no", "nos", "ref", "refs", "eq", "eqs", "tab",
         "dr", "prof", "sp", "spp", "subsp", "var", "approx", "resp", "vol", "suppl", "ed", "eds"}
_BREAK = re.compile(r"([.?!][\"')\]]*)\s+(?=[\"'(\[]*[A-Z0-9])")
_INITIALS = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]?")  # i.e  e.g  U.S
_ID = re.compile(r"(PMC|PMID)[0-9]+")


def split_sentences(text: str) -> list[str]:
    # ponytail: rule-based. A sentence that ends in a single capital ("vitamin D.") is not
    # split from the next one, so that "M. tuberculosis" and "S. Typhimurium" never are.
    # Swap in pysbd if the pilot report's suspect-line share is above 2%.
    text = " ".join(text.split())
    out, start = [], 0
    for m in _BREAK.finditer(text):
        tok = text[start:m.end(1)].split()[-1].rstrip("\"')].?!").lstrip("\"'([")  # "(Fig."
        if m.group(1)[0] == "." and (
            tok.lower() in _ABBR or (len(tok) == 1 and tok.isalpha()) or _INITIALS.fullmatch(tok)
        ):
            continue
        out.append(text[start:m.end(1)])
        start = m.end()
    if text[start:]:
        out.append(text[start:])
    return out


def paper_dir(pid: str, root: Path = PAPERS) -> Path:
    """The one place that knows the folder layout. Refuses anything that is not a paper id."""
    if not _ID.fullmatch(pid):
        raise ValueError(f"not a paper id: {pid!r}")
    return root / pid


def _lines(b: Block) -> list[str]:
    if b.kind == "table":
        return [r for r in (" ".join(row.split()) for row in b.text.split("\n")) if r]
    if b.kind == "title":
        return [t] if (t := " ".join(b.text.split())) else []
    out = split_sentences(b.text)
    if b.kind == "caption" and b.label and len(out) > 1 and out[0] == b.label.rstrip(".") + ".":
        out[0:2] = [f"{out[0]} {out[1]}"]  # "Figure 1." is not a line of its own
    return out


def _abstract_blocks(abstract: str) -> list[Block]:
    return [Block("abstract", ("Abstract",), x) for x in abstract.split("\n") if x.strip()]


def _with_front(record: dict, blocks: list[Block]) -> list[Block]:
    """`blocks` with the record's title and abstract in front where they lack them."""
    blocks = list(blocks)
    if not any(b.kind == "title" for b in blocks):
        blocks.insert(0, Block("title", (), record["title"]))
    if not any(b.kind == "abstract" for b in blocks):
        blocks[1:1] = _abstract_blocks(record["abstract"])
    return blocks


def _write(meta: dict, blocks: list[Block], root: Path) -> str:
    """The folder for meta["id"]: content.lines, sections.json, then meta.json (with n_lines)."""
    lines, sections = [], []
    for b in blocks:
        if new := _lines(b):
            sections.append({"kind": b.kind, "section": list(b.section), "label": b.label,
                             "first": len(lines) + 1, "last": len(lines) + len(new)})
            lines += new
    meta = meta | {"n_lines": len(lines)}
    d = paper_dir(meta["id"], root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").unlink(missing_ok=True)  # incomplete until the new one lands
    (d / "content.lines").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    (d / "sections.json").write_text(json.dumps(sections), encoding="utf-8")
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "meta.json")
    return meta["id"]


def _record_meta(record: dict) -> dict:
    return {k: record[k] for k in ("pmid", "pmcid", "doi", "title", "authors", "journal", "date",
                                   "year", "pub_types", "mesh")}


def build_paper(record: dict, pmc_meta: dict | None, blocks: list[Block] | None,
                root: Path = PAPERS) -> str:
    """Write the paper's folder (meta.json last) and return its id. An abstract-only build
    leaves a folder read from the user's PDF as it is."""
    full = pmc_meta is not None and blocks is not None
    if full:
        pid, source = record["pmcid"], "pmc"
        blocks = _with_front(record, blocks)
    else:
        pid, source, pmc_meta = f"PMID{record['pmid']}", "pubmed", {}
        if (paper_dir(pid, root) / "meta.json").exists() and read_meta(pid, root)["source"] == "pdf":
            return pid
        blocks = [Block("title", (), record["title"]), *_abstract_blocks(record["abstract"])]

    is_manuscript = bool(pmc_meta.get("is_manuscript"))
    license_code = pmc_meta.get("license_code")
    _write({
        "id": pid, **_record_meta(record), "source": source, "has_fulltext": full,
        "license_code": license_code, "is_manuscript": is_manuscript,
        "is_retracted": bool(pmc_meta.get("is_retracted"))
        or "Retracted Publication" in record["pub_types"],
        "version": pmc_meta.get("version"),
        "editions": editions_for(license_code, source, is_manuscript),
    }, blocks, root)

    if full and (old := paper_dir(f"PMID{record['pmid']}", root)).exists():
        shutil.rmtree(old)  # this record was abstract-only, or read from a PDF, on an earlier run
    return pid


def build_pdf_paper(record: dict, blocks: list[Block], extra: dict, root: Path = PAPERS) -> str:
    """The folder PMID<n> for a paper read from the user's PDF: full text, personal only, the
    title and abstract from the PubMed record, then `blocks`; `extra` joins meta.json."""
    return _write({
        "id": f"PMID{record['pmid']}", **_record_meta(record), "source": "pdf",
        "has_fulltext": True, "license_code": None, "is_manuscript": False,
        "is_retracted": "Retracted Publication" in record["pub_types"], "version": None,
        "editions": editions_for(None, "pdf", False), **extra,
    }, _with_front(record, blocks), root)


def read_meta(pid: str, root: Path = PAPERS) -> dict:
    return json.loads((paper_dir(pid, root) / "meta.json").read_text(encoding="utf-8"))


def read_blocks(pid: str, root: Path = PAPERS) -> list[dict]:
    return json.loads((paper_dir(pid, root) / "sections.json").read_text(encoding="utf-8"))


def read_lines(pid: str, first: int, last: int, root: Path = PAPERS) -> list[str]:
    """Lines first to last, 1-based and inclusive."""
    text = (paper_dir(pid, root) / "content.lines").read_text(encoding="utf-8")
    return text.split("\n")[first - 1:last]
