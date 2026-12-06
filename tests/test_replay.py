"""Replay: the stored claims asked again from the cache alone, and two runs compared."""

import json

from conftest import FakeClaude, answer, hits_on, keeping_jev

from doculib.api import SupportRequest, support_body
from doculib.config import JUDGE_MODEL
from doculib.decisions import open_decisions
from doculib.judge import judge
from doculib.replay import capture, claim_texts, diff, normalize


def test_claim_texts_from_saved_answers(tmp_path):
    (tmp_path / "experiment").mkdir()
    (tmp_path / "experiment" / "run.json").write_text(json.dumps({"claims": [{"text": "A claim."}]}))
    (tmp_path / "x.json").write_text(json.dumps({"claim": "B claim.", "supports": []}))
    (tmp_path / "y.ndjson").write_text(
        json.dumps({"event": "done", "response": {"claim": "A  claim."}}) + "\n")
    (tmp_path / "papers").mkdir()
    (tmp_path / "papers" / "z.json").write_text(json.dumps({"claim": "C.", "supports": []}))
    assert claim_texts(tmp_path) == ["A claim.", "B claim."]


def _first(three_passages):
    papers, db, _ = three_passages
    con = open_decisions(db)
    fake = FakeClaude(answer)
    j = judge("Is DnaN a target?", "personal", con=con, search_fn=lambda q, e, n: hits_on(111, 222, 333),
              http=keeping_jev(), call=fake, db_path=db, root=papers)
    body = support_body(j, SupportRequest(claim="Is DnaN a target?"), papers)
    return papers, db, con, body


def test_normalize_drops_volatile_fields(three_passages):
    *_, body = _first(three_passages)
    n = normalize(body)
    assert not {"id", "timing_ms", "cost", "gate"} & n.keys()
    item = n["supports"][0]
    assert list(item) == ["passage_id", "bucket", "evidence_lines", "flagged", "reason",
                          "provisional", "decided_by", "strength", "paper"]
    assert item["bucket"] == "supports"
    assert list(item["paper"]) == ["id", "title", "design", "citations", "is_retracted"]


def test_capture_reads_only_the_cache(three_passages, tmp_path):
    papers, _db, con, body = _first(three_passages)
    calls = con.execute("SELECT count(*) FROM calls").fetchone()[0]
    out = tmp_path / "out.jsonl"
    n = capture(["Is DnaN a target?"], con=con, search_fn=lambda q, e, n: hits_on(111, 222, 333),
                root=papers, out=out)
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert n == len(lines) == 2  # reread False and True
    first = lines[0]
    assert "error" not in first and first["judge_model"] == JUDGE_MODEL and first["reread"] is False
    assert first["answer"] == normalize(body)
    assert con.execute("SELECT count(*) FROM calls").fetchone()[0] == calls


def test_capture_unstored_claim(three_passages, tmp_path):
    papers, db, _ = three_passages
    out = tmp_path / "out.jsonl"
    capture(["Never typed."], con=open_decisions(db), search_fn=lambda q, e, n: [], root=papers,
            out=out)
    assert json.loads(out.read_text())["error"] == "claim not stored"


def _item(pid, paper):
    return {"passage_id": pid, "bucket": "supports", "evidence_lines": [3], "flagged": False,
            "reason": None, "provisional": False, "decided_by": "claude", "strength": "strong",
            "paper": {"id": paper, "title": "T", "design": None, "citations": 0,
                      "is_retracted": False}}


def _run(path, items):
    answer = {k: [] for k in ("supports", "refutes", "near_misses", "neutral", "provisional")}
    answer["supports"] = items
    path.write_text(json.dumps({"text": "c", "claim_model": "m", "judge_model": "j",
                                "reread": False, "answer": answer}) + "\n")


def test_diff_maps_ids(tmp_path):
    b, a = tmp_path / "b.jsonl", tmp_path / "a.jsonl"
    _run(b, [_item("PMID111:2-4", "PMID111")])
    _run(a, [_item("UP111-abc:2-4", "UP111-abc")])
    report = diff(b, a, {"PMID111": "UP111-abc"})
    assert "1 of 1 line keys identical" in report and "DIFFERS" not in report
    _run(a, [_item("UP111-abc:2-4", "UP111-abc"), _item("PMID222:2-4", "PMID222")])
    report = diff(b, a, {"PMID111": "UP111-abc"})
    assert "'c'" in report and "supports: PMID222:2-4 only in after" in report
