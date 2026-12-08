"""The pilot: python -m doculib.tools.pilot {harvest,build,index,report}."""

import argparse
import gzip
import hashlib
import json
import os
import random
import statistics
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import structlog

from doculib.config import (
    COLLECTION,
    DISK_BUDGET_GB,
    EFETCH_BATCH,
    OA_FILTER,
    PMC_FILTER,
    S3_WORKERS,
    TB_QUERY,
)
from doculib.db import Db, connect, rebuild
from doculib.folders import build_paper, read_blocks, read_lines
from doculib.jats import parse_jats
from doculib.logs import configure
from doculib.pmc import fetch_article, load_article, retrying_get, write_gz
from doculib.pubmed import efetch, enumerate_pmids, parse_records
from doculib.settings import Settings, get_settings

QUERIES = [
    "griselimycin DnaN sliding clamp",
    "isocitrate lyase persistence",
    "bedaquiline ATP synthase",
    "vitamin D supplementation tuberculosis treatment outcome",
    "non-replicating hypoxia Wayne model",
]
MEASURED_2026_12_04 = {"all": 314_234, "pmc": 98_205, "oa": 66_636}
STRATA = ("oa", "pmc_not_oa", "no_pmc")


_log = structlog.get_logger(__name__)


def log(*a: object) -> None:
    _log.info(" ".join(map(str, a)))


def sample_roster(
    ids_all: list[int],
    ids_pmc: list[int],
    ids_oa: list[int],
    n_oa: int,
    n_pmc: int,
    n_abs: int,
    seed: int,
) -> dict[str, list[int]]:
    """A stratified, repeatable sample. A stratum smaller than its n is taken whole."""
    rng = random.Random(seed)  # noqa: S311 - a repeatable sample, not a secret
    oa, pmc = set(ids_oa), set(ids_pmc)
    strata = {
        "oa": sorted(oa),
        "pmc_not_oa": sorted(pmc - oa),
        "no_pmc": sorted(set(ids_all) - pmc - oa),
    }
    want = {"oa": n_oa, "pmc_not_oa": n_pmc, "no_pmc": n_abs}
    return {
        k: sorted(v if len(v) <= want[k] else rng.sample(v, want[k])) for k, v in strata.items()
    }


def _records(raw: Path) -> dict[int, dict[str, Any]]:
    """Every record in every efetch batch on disk, by PMID."""
    return {
        r["pmid"]: r
        for f in sorted((raw / "pubmed").glob("*.xml.gz"))
        for r in parse_records(gzip.decompress(f.read_bytes()))
    }


def _roster(raw: Path) -> dict[str, Any]:
    full = raw / "roster-full.json.gz"
    path = full if full.exists() else raw / "roster.json.gz"
    roster: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
    return roster


def _hit_rates(
    raw: Path, sample: dict[str, Any], records: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    out = {}
    for k in STRATA:
        pmcids = [records[i]["pmcid"] for i in sample[k] if i in records and records[i]["pmcid"]]
        found = sum((raw / "pmc" / f"{p}.json.gz").exists() for p in pmcids)
        out[k] = {
            "sampled": len(sample[k]),
            "asked": len(pmcids),
            "found": found,
            "share": found / len(pmcids) if pmcids else 0.0,
        }
    return out


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def _alloc(p: Path) -> int:
    """Allocated bytes (st_blocks * 512) of a file, or of a tree including its directories."""
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_blocks * 512

    def alloc(f: Path) -> int:
        try:
            return f.stat().st_blocks * 512  # follows links: the HF cache links into a shared store
        except OSError:  # a broken link
            return 0

    return sum(map(alloc, [p, *p.rglob("*")]))


def harvest(
    client: httpx.Client,
    raw: Path,
    n_oa: int = 1400,
    n_pmc: int = 200,
    n_abs: int = 400,
    seed: int = 20261204,
    everything: bool = False,
) -> dict[str, Any]:
    """Roster, PubMed records, then bucket files. Nothing on disk is fetched again."""
    before = _size(raw)
    path = raw / ("roster-full.json.gz" if everything else "roster.json.gz")
    if path.exists():
        roster = json.loads(gzip.decompress(path.read_bytes()))
    else:
        log("enumerating PubMed ids")
        ids_all = enumerate_pmids(client, TB_QUERY)
        ids_pmc = enumerate_pmids(client, f"({TB_QUERY}) AND {PMC_FILTER}")
        ids_oa = enumerate_pmids(client, f"({TB_QUERY}) AND {OA_FILTER}")
        n = len(ids_all)
        sample = (
            sample_roster(ids_all, ids_pmc, ids_oa, n, n, n, seed)
            if everything
            else sample_roster(ids_all, ids_pmc, ids_oa, n_oa, n_pmc, n_abs, seed)
        )
        roster = {
            "query": TB_QUERY,
            "date": date.today().isoformat(),
            "seed": seed,
            "counts": {"all": len(ids_all), "pmc": len(ids_pmc), "oa": len(ids_oa)},
            "sample": sample,
        }
        raw.mkdir(parents=True, exist_ok=True)
        write_gz(path, json.dumps(roster).encode())

    ids = sorted({i for v in roster["sample"].values() for i in v})
    (raw / "pubmed").mkdir(parents=True, exist_ok=True)
    log(f"efetch: {len(ids)} ids")
    for n in range(0, len(ids), EFETCH_BATCH):
        batch = ids[n : n + EFETCH_BATCH]
        name = hashlib.sha1(",".join(map(str, batch)).encode(), usedforsecurity=False).hexdigest()[
            :16
        ]
        f = raw / "pubmed" / f"{name}.xml.gz"
        if f.exists():
            continue
        xml = efetch(client, batch)
        if not parse_records(xml):  # an error page is never kept as a batch
            raise RuntimeError(f"efetch returned no records for PMIDs {batch[0]}..{batch[-1]}")
        write_gz(f, xml)
        if n // EFETCH_BATCH % 50 == 0:
            log(f"efetch: {n + len(batch)} of {len(ids)}")

    records = _records(raw)
    wanted = set(ids)
    pmcids = sorted({r["pmcid"] for r in records.values() if r["pmid"] in wanted and r["pmcid"]})
    log(f"bucket: {len(pmcids)} PMCIDs")
    get = retrying_get(client)
    with ThreadPoolExecutor(S3_WORKERS) as pool:
        for i, _ in enumerate(pool.map(lambda p: fetch_article(get, p, raw / "pmc"), pmcids), 1):
            if i % 5000 == 0:
                log(f"bucket: {i} of {len(pmcids)}")
    return {
        "counts": roster["counts"],
        "sampled": {k: len(v) for k, v in roster["sample"].items()},
        "hit_rate": _hit_rates(raw, roster["sample"], records),
        "bytes_written": _size(raw) - before,
    }


def build(raw: Path, root: Path, db: Db) -> dict[str, Any]:
    """Paper folders from the raw files, then the database's papers. Deletes no folder."""
    fulltext: set[str] = set()
    abstract_only: set[str] = set()
    failures: set[str] = set()
    for rec in _records(raw).values():
        art = blocks = None
        if rec["pmcid"]:
            try:
                art = load_article(rec["pmcid"], raw / "pmc")
                if art:
                    blocks = parse_jats(art[1])
                    if not any(b.kind == "para" for b in blocks):
                        raise ValueError("no body paragraphs")
            except (ET.ParseError, ValueError, OSError, EOFError):
                failures.add(rec["pmcid"])
                art = blocks = None
        pid = build_paper(rec, art[0] if art else None, blocks, root)
        (fulltext if art else abstract_only).add(pid)
    _, n_passages = rebuild(db, root)
    return {
        "papers": len(fulltext | abstract_only),
        "fulltext": len(fulltext),
        "abstract_only": len(abstract_only),
        "parse_failures": sorted(failures),
        "passages": n_passages,
    }


def index(db: Db, s: Settings) -> dict[str, Any]:
    from qdrant_client import QdrantClient

    from doculib.index import ensure_collection, index_passages, load_models, prune

    dense, sparse = load_models()
    client = QdrantClient(s.qdrant_url, api_key=s.qdrant_api_key, timeout=300)
    ensure_collection(client, datatype=s.dense_datatype)
    t = time.perf_counter()
    added = index_passages(client, db, dense, sparse, s.papers, batch=256)
    seconds = time.perf_counter() - t
    out = {
        "added": added,
        "seconds": round(seconds, 1),
        "passages_per_second": round(added / seconds, 1) if seconds else 0.0,
        "pruned": prune(client, db),
    }
    if added:  # the report reads the speed of the last run that embedded anything
        (s.data / "pilot").mkdir(parents=True, exist_ok=True)
        (s.data / "pilot" / "index.json").write_text(json.dumps(out))
    return out


def project(
    per: dict[str, Any], counts: dict[str, Any], fixed_bytes: int, budget_gb: float = DISK_BUDGET_GB
) -> dict[str, Any]:
    """Scale the pilot's per-paper measurements (bytes) to the enumerated totals."""
    n_ft = counts["oa"] * per["hit_oa"] + (counts["pmc"] - counts["oa"]) * per["hit_pmc_not_oa"]
    n_abs = counts["all"] - n_ft
    passages = n_ft * per["passages_ft"] + n_abs * per["passages_abs"]
    parts = {
        "raw": n_ft * per["raw_ft"] + counts["all"] * per["raw_pubmed"],
        "folders": n_ft * per["folder_ft"] + n_abs * per["folder_abs"],
        "mongo": passages * per["mongo_per_passage"],
        "qdrant": passages * per["qdrant_per_passage"],
        "fixed": fixed_bytes,
    }
    total = sum(parts.values())
    total_float16 = total - passages * 768 * 2
    total_gb, total_float16_gb = total / 1e9, total_float16 / 1e9
    return {
        "fulltext": n_ft,
        "abstract_only": n_abs,
        "passages": passages,
        "gb": {k: v / 1e9 for k, v in parts.items()},
        "total_gb": total_gb,
        "total_float16_gb": total_float16_gb,
        "fits": total_gb <= budget_gb,
        "fits_float16": total_float16_gb <= budget_gb,
    }


def _pct(xs: list[Any], q: float) -> Any:
    s = sorted(xs)
    return s[round(q * (len(s) - 1))] if s else 0


def _table(head: list[Any], rows: list[Any]) -> str:
    out = ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def report(db: Db, settings: Settings, out: Path) -> str:
    from qdrant_client import QdrantClient

    from doculib.index import load_models, search

    roster, records = _roster(settings.raw), _records(settings.raw)
    sample, counts = roster["sample"], roster["counts"]
    docs = list(db.papers.find())
    passages = sorted(
        ({**p, "paper_id": d["_id"]} for d in docs for p in d["passages"]), key=lambda p: p["id"]
    )
    ids = {d["id"] for d in docs}
    by_paper = Counter(p["paper_id"] for p in passages)
    s = []

    s.append(
        "## Counts\n\n"
        + _table(
            ["", "all", "in PMC", "open access"],
            [
                ["enumerated " + roster["date"], *(f"{counts[k]:,}" for k in ("all", "pmc", "oa"))],
                ["2026-12-04", *(f"{MEASURED_2026_12_04[k]:,}" for k in ("all", "pmc", "oa"))],
                [
                    "difference",
                    *(
                        f"{counts[k] / MEASURED_2026_12_04[k] - 1:+.1%}"
                        for k in ("all", "pmc", "oa")
                    ),
                ],
            ],
        )
        + "\n\nSampled: "
        + ", ".join(f"{k} {len(sample[k]):,}" for k in STRATA)
        + f"; {len(docs):,} papers in the database."
    )

    hits = _hit_rates(settings.raw, sample, records)
    built = {
        k: sum(1 for i in sample[k] if i in records and records[i]["pmcid"] in ids) for k in STRATA
    }
    s.append(
        "## Bucket hit rate\n\nAsked: sampled records with a PMCID. Full text: the share of "
        "the stratum that became a full-text folder.\n\n"
        + _table(
            ["stratum", "sampled", "asked", "found", "share", "full text built", "share"],
            [
                [
                    k,
                    h["sampled"],
                    h["asked"],
                    h["found"],
                    f"{h['share']:.1%}",
                    built[k],
                    f"{built[k] / h['sampled']:.1%}" if h["sampled"] else "-",
                ]
                for k, h in hits.items()
            ],
        )
    )

    lic = Counter(d["license_code"] or "(none: abstract only)" for d in docs)
    public = {d["id"] for d in docs if "public" in d["editions"]}
    s.append(
        "## Licences and editions\n\n"
        + _table(["licence", "papers"], lic.most_common())
        + f"\n\nPublic: {len(public) / max(len(docs), 1):.1%} of papers, "
        f"{sum(p['paper_id'] in public for p in passages) / max(len(passages), 1):.1%}"
        " of passages."
    )

    batch_files = list((settings.raw / "pubmed").glob("*.xml.gz"))
    raw_pubmed = sum(map(_alloc, batch_files)) / max(len(records), 1)
    per_kind: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    suspects, lines_seen = 0, 0
    examples: list[str] = []
    for d in docs:
        kind = "fulltext" if d["source"] == "pmc" else "abstract_only"
        lines = read_lines(d["id"], 1, d["n_lines"], settings.papers)
        raw_b = raw_pubmed + (
            sum(_alloc(settings.raw / "pmc" / f"{d['pmcid']}.{x}") for x in ("xml.gz", "json.gz"))
            if kind == "fulltext"
            else 0
        )
        k = per_kind[kind]
        k["raw"].append(raw_b)
        k["folder"].append(_alloc(settings.papers / d["id"]))
        k["lines"].append(d["n_lines"])
        k["passages"].append(by_paper[d["id"]])
        k["words"].append(sum(len(x.split()) for x in lines))
        for b in read_blocks(d["id"], settings.papers):
            if b["kind"] == "table":
                continue
            for line in lines[b["first"] - 1 : b["last"]]:
                lines_seen += 1
                if line[:1].islower() or len(line.split()) < 3:
                    suspects += 1
                    if len(examples) < 15:
                        examples.append(f"{d['id']}: {line}")
    mean = {kind: {m: statistics.fmean(v) for m, v in k.items()} for kind, k in per_kind.items()}
    s.append(
        "## Per-paper sizes\n\nMeans. Raw and folder sizes are allocated bytes "
        "(st_blocks * 512); raw includes the paper's share of its PubMed batch file.\n\n"
        + _table(
            ["", "papers", "raw bytes", "folder bytes", "lines", "passages", "words"],
            [
                [
                    kind,
                    len(per_kind[kind]["raw"]),
                    *(f"{mean[kind][m]:,.0f}" for m in ("raw", "folder", "lines")),
                    f"{mean[kind]['passages']:.1f}",
                    f"{mean[kind]['words']:,.0f}",
                ]
                for kind in mean
            ],
        )
    )

    words = [p["n_words"] for p in passages]
    n = max(len(words), 1)
    s.append(
        "## Passages\n\n"
        + _table(["kind", "passages"], Counter(p["kind"] for p in passages).most_common())
        + f"\n\nTotal {len(passages):,}. Words at the 5th, 50th and 95th percentile: "
        f"{_pct(words, 0.05)}, {_pct(words, 0.5)}, {_pct(words, 0.95)}. Under 50 words: "
        f"{sum(w < 50 for w in words) / n:.1%}. Over 350: {sum(w > 350 for w in words) / n:.1%}."
    )

    s.append(
        f"## Sentence-split suspects\n\n{suspects:,} of {lines_seen:,} lines "
        f"({suspects / max(lines_seen, 1):.2%}) start lowercase or have under 3 words "
        "(table lines left out). Examples:\n\n" + "\n".join(f"- `{e}`" for e in examples)
    )

    with_xml = {
        r["pmcid"]
        for r in records.values()
        if r["pmcid"] and (settings.raw / "pmc" / f"{r['pmcid']}.json.gz").exists()
    }
    failures = sorted(with_xml - ids)
    s.append(
        f"## Parse failures\n\n{len(failures)} of {len(with_xml)} papers with bucket files "
        f"({len(failures) / max(len(with_xml), 1):.1%}) fell back to the abstract: "
        + (", ".join(failures) or "none")
        + "."
    )

    # measurements that need the models and Qdrant
    speed = (
        json.loads(kept.read_text())
        if (kept := settings.data / "pilot" / "index.json").exists()
        else {}
    )
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=300)
    points = client.count(COLLECTION).count
    du = subprocess.run(
        ["docker", "exec", "doculib-qdrant", "du", "-sk", "/qdrant/storage"],  # noqa: S607 - docker from PATH
        capture_output=True,
        text=True,
        check=True,
    )
    qdrant_bytes = int(du.stdout.split()[0]) * 1024
    st = next(db.papers.aggregate([{"$collStats": {"storageStats": {}}}]))["storageStats"]
    mongo_bytes = st["storageSize"] + st["totalIndexSize"]
    dense, sparse = load_models()
    times: dict[int, list[float]] = {20: [], 120: []}
    for limit, ms in times.items():
        for q in QUERIES:
            for _ in range(3):
                t = time.perf_counter()
                search(client, dense, sparse, q, "personal", limit)
                ms.append((time.perf_counter() - t) * 1000)

    ft, ab = mean.get("fulltext", {}), mean.get("abstract_only", {})
    sampled = {k: len(sample[k]) for k in STRATA}
    per = {
        "hit_oa": built["oa"] / max(sampled["oa"], 1),
        "hit_pmc_not_oa": built["pmc_not_oa"] / max(sampled["pmc_not_oa"], 1),
        "passages_ft": ft.get("passages", 0),
        "passages_abs": ab.get("passages", 0),
        "raw_ft": ft.get("raw", 0) - raw_pubmed,
        "raw_pubmed": raw_pubmed,
        "folder_ft": ft.get("folder", 0),
        "folder_abs": ab.get("folder", 0),
        "mongo_per_passage": mongo_bytes / max(len(passages), 1),
        "qdrant_per_passage": qdrant_bytes / max(points, 1),
    }
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    fixed = {
        ".venv": _alloc(Path(".venv")),
        "granite model": _alloc(
            hf_home / "hub" / "models--ibm-granite--granite-embedding-english-r2"
        ),
        "bm25 model": _alloc(
            Path(
                os.environ.get(
                    "FASTEMBED_CACHE_PATH", Path(tempfile.gettempdir()) / "fastembed_cache"
                )
            )
        ),
    }
    p = project(per, counts, sum(fixed.values()))

    pps = speed.get("passages_per_second", 0)
    s.append(
        f"## Embedding speed\n\n{pps} passages a second ({speed.get('added', 0):,} passages "
        f"in {speed.get('seconds', 0)} s, dense and BM25 together). At that speed the "
        f"projected {p['passages']:,.0f} passages take "
        + (f"{p['passages'] / pps / 3600:.1f} hours." if pps else "(no measurement).")
    )
    s.append(
        f"## Index size\n\nQdrant storage {qdrant_bytes / 1e6:,.1f} MB for {points:,} points "
        f"({per['qdrant_per_passage']:,.0f} bytes a passage, dense vectors stored as "
        f"{settings.dense_datatype}; fixed overheads are spread over few points at pilot scale, so "
        f"this overestimates). MongoDB's papers {mongo_bytes / 1e6:,.1f} MB "
        f"({per['mongo_per_passage']:,.0f} bytes a passage)."
    )
    s.append(
        "## Search latency\n\nFive queries, three runs each, in process (query embedding "
        "and Qdrant), personal edition.\n\n"
        + _table(
            ["limit", "median ms", "slowest ms"],
            [[k, f"{statistics.median(v):.0f}", f"{max(v):.0f}"] for k, v in times.items()],
        )
    )
    s.append(
        "## Projection to the full slice\n\n"
        + _table(
            ["", "value"],
            [
                ["full-text papers", f"{p['fulltext']:,.0f}"],
                ["abstract-only", f"{p['abstract_only']:,.0f}"],
                ["passages", f"{p['passages']:,.0f}"],
                *[[f"{k} GB", f"{v:.2f}"] for k, v in p["gb"].items()],
                ["total GB", f"{p['total_gb']:.2f}"],
                ["total GB, float16 vectors", f"{p['total_float16_gb']:.2f}"],
                ["budget GB", DISK_BUDGET_GB],
            ],
        )
        + "\n\nFixed costs: "
        + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in fixed.items())
        + ".\n\nPer-paper inputs: "
        + ", ".join(f"{k} {v:,.3f}" for k, v in per.items())
        + "."
    )
    verdict = (
        "fits at float32"
        if p["fits"]
        else "fits only at float16"
        if p["fits_float16"]
        else "does not fit"
    )
    s.append(f"## Verdict\n\n`{verdict}`")

    shown = random.Random(1).sample(passages, min(10, len(passages)))  # noqa: S311 - a repeatable sample, not a secret
    s.append(
        "## Ten random passages\n\n"
        + "\n\n".join(
            f"### {r['id']} ({r['kind']}, {r['section'] or 'no section'})\n\n"
            + "\n".join(
                f"> {x}" for x in read_lines(r["paper_id"], r["first"], r["last"], settings.papers)
            )
            for r in shown
        )
    )

    text = f"# doculib pilot report, {date.today().isoformat()}\n\n" + "\n\n".join(s) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("harvest").add_argument("--everything", action="store_true")
    sub.add_parser("build")
    sub.add_parser("index").add_argument("--sync-editions", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "harvest":
        with httpx.Client(timeout=60) as client:
            res = harvest(client, s.raw, everything=a.everything)
    elif a.cmd == "build":
        res = build(s.raw, s.papers, connect(s.mongo, s.mongo_db))
    elif a.cmd == "index":
        res = index(connect(s.mongo, s.mongo_db), s)
        if a.sync_editions:
            from qdrant_client import QdrantClient

            from doculib.index import sync_editions

            qdrant = QdrantClient(s.qdrant_url, api_key=s.qdrant_api_key, timeout=300)
            sync_editions(qdrant, connect(s.mongo, s.mongo_db))
            res["editions_synced"] = True
    else:  # the full slice's report does not overwrite the pilot's
        full = (s.raw / "roster-full.json.gz").exists()
        path = s.data / "pilot" / ("report-full.md" if full else "report.md")
        report(connect(s.mongo, s.mongo_db), s, path)
        res = {"report": str(path)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
