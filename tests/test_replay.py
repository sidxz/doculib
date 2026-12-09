"""Replay: the stored claims asked again from the cache alone, and two runs compared."""

import json
from dataclasses import replace

from conftest import CLAIM, TEST, FakeClaude, answer, hits_on, keeping_jev, mongo_db

from doculib.claims import claim_key, parse_claim
from doculib.config import DEFAULT_MODELS
from doculib.decisions import put
from doculib.judge import judge
from doculib.tools.replay import capture, diff, normalize, stored_texts
from doculib.web.answers import SupportRequest, support_body

CLAIM_MODEL, JUDGE_MODEL = DEFAULT_MODELS["claim"], DEFAULT_MODELS["judge"]


def test_stored_texts_from_claim_decisions(tmp_path):
    db = mongo_db(tmp_path)
    parse_claim(db, FakeClaude(answer), "Is  DnaN a target?")
    old = claim_key("Old one.")
    put(
        db,
        replace(old, prompt_sha="old"),
        {"text": "Old one.", "claim": CLAIM.model_dump(), "claim_sha": "x"},
        None,
        None,
    )
    assert stored_texts(db) == [("Is DnaN a target?", CLAIM_MODEL)]


def _first(three_passages):
    papers, db, _ = three_passages
    fake = FakeClaude(answer)
    j = judge(
        "Is DnaN a target?",
        "personal",
        db=db,
        viewer="local",
        search_fn=lambda q, e, n, v: hits_on(111, 222, 333),
        http=keeping_jev(),
        call=fake,
        root=papers,
    )
    body = support_body(j, SupportRequest(claim="Is DnaN a target?"), papers, TEST)
    return papers, db, body


def test_normalize_drops_volatile_fields(three_passages):
    *_, body = _first(three_passages)
    n = normalize(body)
    assert not {"id", "timing_ms", "cost", "gate"} & n.keys()
    item = n["supports"][0]
    assert list(item) == [
        "passage_id",
        "bucket",
        "evidence_lines",
        "flagged",
        "reason",
        "provisional",
        "decided_by",
        "strength",
        "paper",
    ]
    assert item["bucket"] == "supports"
    assert list(item["paper"]) == ["id", "title", "design", "citations", "is_retracted"]


def test_capture_reads_only_the_cache(three_passages, tmp_path):
    papers, db, body = _first(three_passages)
    calls = db.calls.count_documents({})
    out = tmp_path / "out.jsonl"
    n = capture(
        [("Is DnaN a target?", CLAIM_MODEL)],
        db=db,
        viewer="local",
        search_fn=lambda q, e, n, v: hits_on(111, 222, 333),
        s=TEST.model_copy(update={"data": papers.parent}),
        out=out,
    )
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert n == len(lines) == 2  # reread False and True
    first = lines[0]
    assert "error" not in first and first["judge_model"] == JUDGE_MODEL and first["reread"] is False
    assert first["answer"] == normalize(body)
    assert db.calls.count_documents({}) == calls


def test_capture_asks_as_the_server_does(three_passages, tmp_path):
    papers, db, _ = _first(three_passages)
    seen = set()
    capture(
        [("Is DnaN a target?", CLAIM_MODEL)],
        db=db,
        viewer="local",
        s=TEST.model_copy(update={"data": papers.parent}),
        out=tmp_path / "out.jsonl",
        search_fn=lambda q, e, n, v: seen.add(v) or hits_on(111, 222, 333),
    )
    assert seen == {"local"}  # its uploads are in the answers the server gives


def test_capture_unstored_claim(three_passages, tmp_path):
    papers, db, _ = three_passages
    out = tmp_path / "out.jsonl"
    capture(
        [("Never typed.", CLAIM_MODEL)],
        db=db,
        viewer="local",
        search_fn=lambda q, e, n, v: [],
        s=TEST.model_copy(update={"data": papers.parent}),
        out=out,
    )
    assert json.loads(out.read_text())["error"] == "claim not stored"


def _item(pid, paper):
    return {
        "passage_id": pid,
        "bucket": "supports",
        "evidence_lines": [3],
        "flagged": False,
        "reason": None,
        "provisional": False,
        "decided_by": "claude",
        "strength": "strong",
        "paper": {"id": paper, "title": "T", "design": None, "citations": 0, "is_retracted": False},
    }


def _run(path, items):
    answer = {k: [] for k in ("supports", "refutes", "near_misses", "neutral", "provisional")}
    answer["supports"] = items
    path.write_text(
        json.dumps(
            {"text": "c", "claim_model": "m", "judge_model": "j", "reread": False, "answer": answer}
        )
        + "\n"
    )


def test_diff_maps_ids(tmp_path):
    b, a = tmp_path / "b.jsonl", tmp_path / "a.jsonl"
    _run(b, [_item("PMID111:2-4", "PMID111")])
    _run(a, [_item("UP111-abc:2-4", "UP111-abc")])
    report = diff(b, a, {"PMID111": "UP111-abc"})
    assert "1 of 1 line keys identical" in report and "DIFFERS" not in report
    _run(a, [_item("UP111-abc:2-4", "UP111-abc"), _item("PMID222:2-4", "PMID222")])
    report = diff(b, a, {"PMID111": "UP111-abc"})
    assert "'c'" in report and "supports: PMID222:2-4 only in after" in report


def test_replay_needs_a_viewer(tmp_path):
    import pytest

    from doculib.tools import replay

    with pytest.raises(SystemExit) as e:
        replay.main(["capture", "--out", str(tmp_path / "x.json")])
    assert e.value.code == 2
