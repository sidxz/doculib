"""Sentence splitting, and each paper as a folder: meta.json, content.lines, sections.json."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from doculib.config import PAPERS, editions_for
from doculib.jats import Block

_ABBR = {
    "fig",
    "figs",
    "al",
    "vs",
    "ca",
    "cf",
    "no",
    "nos",
    "ref",
    "refs",
    "eq",
    "eqs",
    "tab",
    "dr",
    "prof",
    "sp",
    "spp",
    "subsp",
    "var",
    "approx",
    "resp",
    "vol",
    "suppl",
    "ed",
    "eds",
}
_BREAK = re.compile(r"([.?!][\"')\]]*)\s+(?=[\"'(\[]*[A-Z0-9])")
_INITIALS = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]?")  # i.e  e.g  U.S
_ID = re.compile(r"(PMC|PMID)[0-9]+|UP[0-9]+-[0-9a-f]{12}")


def split_sentences(text: str) -> list[str]:
    # ponytail: rule-based. A sentence that ends in a single capital ("vitamin D.") is not
    # split from the next one, so that "M. tuberculosis" and "S. Typhimurium" never are.
    # Swap in pysbd if the pilot report's suspect-line share is above 2%.
    text = " ".join(text.split())
    out, start = [], 0
    for m in _BREAK.finditer(text):
        tok = text[start : m.end(1)].split()[-1].rstrip("\"')].?!").lstrip("\"'([")  # "(Fig."
        if m.group(1)[0] == "." and (
            tok.lower() in _ABBR or (len(tok) == 1 and tok.isalpha()) or _INITIALS.fullmatch(tok)
        ):
            continue
        out.append(text[start : m.end(1)])
        start = m.end()
    if text[start:]:
        out.append(text[start:])
    return out


def paper_dir(pid: str, root: Path = PAPERS) -> Path:
    """The one place that knows the folder layout: an upload (UP...) beside the corpus, under
    uploads/. Refuses anything that is not a paper id."""
    if not _ID.fullmatch(pid):
        raise ValueError(f"not a paper id: {pid!r}")
    return root.parent / "uploads" / pid if pid.startswith("UP") else root / pid


def _content_sha(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def upload_id(pmid: int, lines: list[str]) -> str:
    """An upload's copy id: the same text under the same PMID always gets the same id."""
    return f"UP{pmid}-{_content_sha(lines)[:12]}"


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


def _with_front(record: dict[str, Any], blocks: list[Block]) -> list[Block]:
    """`blocks` with the record's title and abstract in front where they lack them."""
    blocks = list(blocks)
    if not any(b.kind == "title" for b in blocks):
        blocks.insert(0, Block("title", (), record["title"]))
    if not any(b.kind == "abstract" for b in blocks):
        blocks[1:1] = _abstract_blocks(record["abstract"])
    return blocks


def _layout(blocks: list[Block]) -> tuple[list[str], list[dict[str, Any]]]:
    """The paper's lines, and its sections as line ranges."""
    lines: list[str] = []
    sections: list[dict[str, Any]] = []
    for b in blocks:
        if new := _lines(b):
            sections.append(
                {
                    "kind": b.kind,
                    "section": list(b.section),
                    "label": b.label,
                    "first": len(lines) + 1,
                    "last": len(lines) + len(new),
                }
            )
            lines += new
    return lines, sections


def _put_meta(d: Path, meta: dict[str, Any]) -> None:
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "meta.json")


def _write(
    meta: dict[str, Any], lines: list[str], sections: list[dict[str, Any]], root: Path
) -> str:
    """The folder for meta["id"]: content.lines, sections.json, then meta.json (with n_lines)."""
    meta = meta | {"n_lines": len(lines)}
    d = paper_dir(meta["id"], root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").unlink(missing_ok=True)  # incomplete until the new one lands
    (d / "content.lines").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    (d / "sections.json").write_text(json.dumps(sections), encoding="utf-8")
    _put_meta(d, meta)
    return str(meta["id"])


def _record_meta(record: dict[str, Any]) -> dict[str, Any]:
    return {
        k: record[k]
        for k in (
            "pmid",
            "pmcid",
            "doi",
            "title",
            "authors",
            "journal",
            "date",
            "year",
            "pub_types",
            "mesh",
        )
    }


def build_paper(
    record: dict[str, Any],
    pmc_meta: dict[str, Any] | None,
    blocks: list[Block] | None,
    root: Path = PAPERS,
) -> str:
    """Write the paper's corpus folder (meta.json last) and return its id."""
    pid: str
    if pmc_meta is not None and blocks is not None:
        full, pid, source = True, record["pmcid"], "pmc"
        blocks = _with_front(record, blocks)
    else:
        full, pid, source, pmc_meta = False, f"PMID{record['pmid']}", "pubmed", {}
        blocks = [Block("title", (), record["title"]), *_abstract_blocks(record["abstract"])]

    is_manuscript = bool(pmc_meta.get("is_manuscript"))
    license_code = pmc_meta.get("license_code")
    _write(
        {
            "id": pid,
            **_record_meta(record),
            "source": source,
            "has_fulltext": full,
            "license_code": license_code,
            "is_manuscript": is_manuscript,
            "is_retracted": bool(pmc_meta.get("is_retracted"))
            or "Retracted Publication" in record["pub_types"],
            "version": pmc_meta.get("version"),
            "editions": editions_for(license_code, source, is_manuscript),
        },
        *_layout(blocks),
        root,
    )

    if full and (old := paper_dir(f"PMID{record['pmid']}", root)).exists():
        shutil.rmtree(old)  # this record was abstract-only on an earlier run
    return pid


def build_upload(
    record: dict[str, Any], blocks: list[Block], extra: dict[str, Any], root: Path = PAPERS
) -> str:
    """The folder uploads/<copy id> for a paper read from a user's PDF, and its id: full text,
    personal only, the title and abstract from the PubMed record, then `blocks`. `extra` (owners,
    pdf_shas, anyway, added_at, was_abstract) joins meta.json, with content_sha, the hash of the
    lines the copy id starts with. What the lines and the record decide wins over `extra`."""
    lines, sections = _layout(_with_front(record, blocks))
    return _write(
        {
            **extra,
            "id": upload_id(record["pmid"], lines),
            **_record_meta(record),
            "source": "pdf",
            "has_fulltext": True,
            "license_code": None,
            "is_manuscript": False,
            "is_retracted": "Retracted Publication" in record["pub_types"],
            "version": None,
            "editions": editions_for(None, "pdf", False),
            "content_sha": _content_sha(lines),
        },
        lines,
        sections,
        root,
    )


def copy_id(record: dict[str, Any], blocks: list[Block]) -> str:
    """The id build_upload would give these blocks, without writing anything."""
    return upload_id(record["pmid"], _layout(_with_front(record, blocks))[0])


def update_meta(pid: str, root: Path = PAPERS, **fields: Any) -> dict[str, Any]:
    """meta.json with `fields` set, replaced whole (never half written); returns it."""
    meta = read_meta(pid, root) | fields
    _put_meta(paper_dir(pid, root), meta)
    return meta


def read_meta(pid: str, root: Path = PAPERS) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads(
        (paper_dir(pid, root) / "meta.json").read_text(encoding="utf-8")
    )
    return meta


def read_blocks(pid: str, root: Path = PAPERS) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = json.loads(
        (paper_dir(pid, root) / "sections.json").read_text(encoding="utf-8")
    )
    return blocks


def read_lines(pid: str, first: int, last: int, root: Path = PAPERS) -> list[str]:
    """Lines first to last, 1-based and inclusive."""
    text = (paper_dir(pid, root) / "content.lines").read_text(encoding="utf-8")
    return text.split("\n")[first - 1 : last]
