import gzip
import json
from pathlib import Path

from conftest import mongo_db

from doculib.tools.pilot import build, project, sample_roster

FIX = Path(__file__).parent / "fixtures"


def test_sample_roster_is_stratified_and_repeatable():
    ids_all, ids_pmc, ids_oa = list(range(1, 1001)), list(range(1, 401)), list(range(1, 201))
    a = sample_roster(ids_all, ids_pmc, ids_oa, 50, 20, 30, seed=7)
    assert a == sample_roster(ids_all, ids_pmc, ids_oa, 50, 20, 30, seed=7)
    assert [len(a[k]) for k in ("oa", "pmc_not_oa", "no_pmc")] == [50, 20, 30]
    assert set(a["oa"]) <= set(range(1, 201))
    assert set(a["pmc_not_oa"]) <= set(range(201, 401))
    assert set(a["no_pmc"]) <= set(range(401, 1001))
    assert (
        len(sample_roster(ids_all, ids_pmc, ids_oa, 500, 20, 30, seed=7)["oa"]) == 200
    )  # stratum taken whole


def test_build_falls_back_to_the_abstract_when_the_xml_is_bad(tmp_path):
    raw, papers, db = tmp_path / "raw", tmp_path / "papers", mongo_db(tmp_path)
    (raw / "pubmed").mkdir(parents=True)
    (raw / "pmc").mkdir()
    (raw / "pubmed" / "a.xml.gz").write_bytes(gzip.compress((FIX / "pubmed.xml").read_bytes()))
    meta = {
        "pmcid": "PMC999",
        "version": 1,
        "license_code": "CC BY",
        "is_manuscript": False,
        "is_retracted": False,
    }
    (raw / "pmc" / "PMC999.xml.gz").write_bytes(gzip.compress(b"<article"))
    (raw / "pmc" / "PMC999.json.gz").write_bytes(gzip.compress(json.dumps(meta).encode()))
    out = build(raw, papers, db)
    assert (out["papers"], out["fulltext"], out["abstract_only"], out["parse_failures"]) == (
        3,
        0,
        3,
        ["PMC999"],
    )
    assert sorted(p.name for p in papers.iterdir()) == ["PMID111", "PMID222", "PMID333"]
    assert out["passages"] == 2  # PMID222 has no abstract


def test_build_uses_good_full_text(tmp_path):
    raw, papers, db = tmp_path / "raw", tmp_path / "papers", mongo_db(tmp_path)
    (raw / "pubmed").mkdir(parents=True)
    (raw / "pmc").mkdir()
    (raw / "pubmed" / "a.xml.gz").write_bytes(gzip.compress((FIX / "pubmed.xml").read_bytes()))
    meta = {
        "pmcid": "PMC999",
        "version": 1,
        "license_code": "CC BY",
        "is_manuscript": False,
        "is_retracted": False,
    }
    (raw / "pmc" / "PMC999.xml.gz").write_bytes(gzip.compress((FIX / "article.xml").read_bytes()))
    (raw / "pmc" / "PMC999.json.gz").write_bytes(gzip.compress(json.dumps(meta).encode()))
    out = build(raw, papers, db)
    assert (out["fulltext"], out["abstract_only"], out["parse_failures"]) == (1, 2, [])
    assert (papers / "PMC999" / "meta.json").exists() and not (papers / "PMID111").exists()


def test_project_scales_the_pilot_to_the_full_slice():
    per = {
        "hit_oa": 1.0,
        "hit_pmc_not_oa": 0.5,
        "passages_ft": 20,
        "passages_abs": 1,
        "raw_ft": 30_000,
        "raw_pubmed": 1_000,
        "folder_ft": 60_000,
        "folder_abs": 12_000,
        "mongo_per_passage": 200,
        "qdrant_per_passage": 5_000,
    }
    p = project(
        per, {"all": 300_000, "pmc": 100_000, "oa": 60_000}, fixed_bytes=2_000_000_000, budget_gb=20
    )
    assert (p["fulltext"], p["abstract_only"], p["passages"]) == (80_000, 220_000, 1_820_000)
    assert p["gb"] == {"raw": 2.7, "folders": 7.44, "mongo": 0.364, "qdrant": 9.1, "fixed": 2.0}
    assert round(p["total_gb"], 3) == 21.604 and round(p["total_float16_gb"], 3) == 18.808
    assert (p["fits"], p["fits_float16"]) == (False, True)
