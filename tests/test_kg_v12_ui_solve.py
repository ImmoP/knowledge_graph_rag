"""KG-12 checks: Solve mode, explicit publication approval, enrichment status, duplicate refusal."""
import hashlib
import json
import threading
import urllib.error
import urllib.request
import uuid

import pytest

import kg
import ui

TEXT = ("FlashAttention uses tiling to reduce memory reads between HBM and SRAM. "
        "KV cache quantization reduces memory at long context. "
        "Long context inference with a KV cache needs memory accounting.")


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention", 0, 14, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    db.close()
    return tmp_path / "kg.sqlite3"


def serve(db_path):
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(db_path)})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(url, fields_list):
    boundary = uuid.uuid4().hex
    chunks = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
              f"{v}\r\n".encode() for k, v in fields_list]
    chunks.append(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(url, data=b"".join(chunks), method="POST",
                                     headers={"Content-Type":
                                              f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def get(url):
    with urllib.request.urlopen(url) as response:
        return response.status, response.read().decode()


def fake_record():
    ev = {"citation": "[P:0-10]", "paper_id": "P", "start": 0, "end": 10,
          "source": "sentence", "via": "combined", "text": TEXT[:10]}
    return {
        "question": "q", "limits": {}, "iterations": [],
        "stop_reason": "external_information_required", "model_calls": 2, "latency_s": 1.0,
        "initial": {"status": "OK", "limitations": [], "evidence": []},
        "final": {"status": "OK", "answer": f"Tiling helps {ev['citation']} and [P:999-1000].",
                  "evidence": [ev],
                  "verification": {"findings": [{"kind": "DIRECT", "text": "Tiling [P:0-10]",
                                                 "citations": [], "issues": []}],
                                   "counts": {"valid_citations": 1, "invalid_citations": 1,
                                              "flagged": 1, "findings": 1}},
                  "calculations": [], "limitations": ["Synthesis incomplete: "
                                                      "SYNTHESIS_LLM_UNAVAILABLE:x"]},
        "gaps": [{"id": 1, "text": "GPU runtime benchmark on 6 GB VRAM",
                  "category": "required_external_information",
                  "resolution_status": "cannot_be_evaluated",
                  "related_subquestion": "How fast?", "why_it_matters": "hardware",
                  "evidence_required": "measured benchmark", "evidence": []}],
        "gaps_initial": [],
        "recovered_evidence": [],
        "queries": [{"gap_id": 1, "query": "kv cache quantization",
                     "candidates": [{"arxiv_id": "2402.02750", "version": 2,
                                     "title": "KIVI: Quantization for KV Cache",
                                     "abstract": "We propose asymmetric 2bit KV quantization.",
                                     "score": 0.81, "license": "", "gap_id": 1,
                                     "gap_query": "kv cache quantization"}]}],
        "acquisitions": [],
        "remaining_limitations": ["gap 1 cannot be evaluated from papers alone: GPU benchmark"],
        "acquire_ids": [], "preview": True,
    }


def test_unsupported_statement_is_not_presented_as_an_ordinary_assumption(tmp_path, monkeypatch):
    db = kg.connect(build(tmp_path, monkeypatch), migrate=False)
    record = fake_record()
    final = record["final"]
    final["answer"] = "Assumption:\n- Faster on every GPU.\n- Same batch size."
    final["verification"]["findings"] = [
        {"kind": "ASSUMPTION", "text": "Faster on every GPU.", "issues": [{"check": "NO_CITATION"}]},
        {"kind": "ASSUMPTION", "text": "Same batch size.", "issues": []}]
    page = ui.solve_html(db, record, "q")
    assert "Unsupported: </strong>Faster on every GPU." in page
    assert "Explicit assumption</td><td>Same batch size." in page
    db.close()


def test_solve_mode_shows_answer_gaps_candidates_and_stop_reason_without_acquiring(tmp_path,
                                                                                   monkeypatch):
    db_path = build(tmp_path, monkeypatch)
    calls = []

    def fake_solve(db, question, **kwargs):
        calls.append(question)
        return fake_record()

    def no_acquire(*a, **k):
        raise AssertionError("preview must not acquire")

    monkeypatch.setattr(kg, "solve", fake_solve)
    monkeypatch.setattr(kg, "integrate_batch", no_acquire)
    httpd, base = serve(db_path)
    try:
        status, page = get(base + "/")
        assert 'value="solve"' in page and "Solve (" in page
        status, page = post(base + "/ask", [("q", "Run a 4B model on 6 GB VRAM"),
                                            ("mode", "solve")])
        assert status == 200 and calls == ["Run a 4B model on 6 GB VRAM"]
        assert "Evidence-grounded answer" in page and "Tiling helps" in page
        # valid citation is linked, invented one is marked, not presented as evidence
        assert 'href="#sev0"' in page and "UNVERIFIED CITATION" in page
        assert "Identified knowledge gaps (1)" in page
        assert "required_external_information" in page
        assert "Recommended publications (1)" in page
        assert "KIVI: Quantization for KV Cache" in page
        assert "asymmetric 2bit KV quantization" in page
        assert "0.810" in page and "knowledge gap #1" in page
        assert "external_information_required" in page
        assert "Remaining unresolved questions" in page and "GPU benchmark" in page
        assert "Preview only: no publication was acquired." in page
        assert "Local model unavailable" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_solve_refuses_unknown_mode_and_concurrent_duplicate_submission(tmp_path, monkeypatch):
    db_path = build(tmp_path, monkeypatch)
    calls = []

    def slow_solve(db, question, **kwargs):
        calls.append(question)
        return fake_record()

    monkeypatch.setattr(kg, "solve", slow_solve)
    httpd, base = serve(db_path)
    try:
        status, page = post(base + "/ask", [("q", "q"), ("mode", "bogus")])
        assert status == 400 and not calls
        assert ui.SOLVE_LOCK.acquire(blocking=False)
        try:
            status, page = post(base + "/ask", [("q", "q"), ("mode", "solve")])
            assert status == 409 and "duplicate submission refused" in page and not calls
            status, page = post(base + "/solve_acquire", [("q", "q"), ("acquire", "2402.02750")])
            assert status == 409 and not calls
        finally:
            ui.SOLVE_LOCK.release()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_approval_acquires_only_explicitly_selected_ids_with_gates(tmp_path, monkeypatch):
    db_path = build(tmp_path, monkeypatch)
    seen = {}

    def fake_batch(db, ids, limit=None, now=None, allow_restricted=False, log=None):
        seen["ids"], seen["allow_restricted"] = list(ids), allow_restricted
        return {"results": [{"arxiv_id": ids[0], "state": "integrated",
                             "detail": "ok", "semantic": {"embedded": 3}}]}

    monkeypatch.setattr(kg, "integrate_batch", fake_batch)
    db = kg.connect(db_path, migrate=False)
    db.execute("INSERT INTO papers (paper_id, title, canonical_sha256, canonical_path, chars,"
               " extraction, assertion_status, ingested_at) VALUES"
               " ('ARXIV:2402.02750','KIVI','x','/tmp/nonexistent.txt',10,'TEST',"
               " 'UNVERIFIED_EXTRACTED','2026-12-12T00:00:00+00:00')")
    db.execute("INSERT INTO claim_runs (paper_id, status, model, done, total, claims, rejected,"
               " detail, started_at) VALUES ('ARXIV:2402.02750','PENDING','m','',4,0,0,'',"
               " '2026-12-12T00:00:00+00:00')")
    db.commit()
    db.close()
    httpd, base = serve(db_path)
    try:
        # nothing selected -> nothing acquired
        status, page = post(base + "/solve_acquire", [("q", "original question")])
        assert status == 400 and "nothing was acquired" in page
        assert seen == {}
        status, page = post(base + "/solve_acquire", [("q", "original question"),
                                                      ("acquire", "2402.02750")])
        assert status == 200
        assert seen == {"ids": ["2402.02750"], "allow_restricted": False}
        assert "Approved acquisition finished" in page
        assert "Partial enrichment" in page and "4 chunks" in page and "PENDING" in page
        assert "Answer the original question again" in page
        assert 'name="q" value="original question"' in page
        assert "Text evidence and citations from this paper are available" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_completed_enrichment_is_distinguished_from_partial(tmp_path, monkeypatch):
    db_path = build(tmp_path, monkeypatch)
    db = kg.connect(db_path, migrate=False)
    db.execute("INSERT INTO papers (paper_id, title, canonical_sha256, canonical_path, chars,"
               " extraction, assertion_status, ingested_at) VALUES"
               " ('ARXIV:1111.11111','Done','x','/tmp/none.txt',10,'TEST',"
               " 'UNVERIFIED_EXTRACTED','2026-12-12T00:00:00+00:00')")
    db.execute("INSERT INTO claim_runs (paper_id, status, model, done, total, claims, rejected,"
               " detail, started_at) VALUES ('ARXIV:1111.11111','COMPLETE','m','0,1',2,5,0,'',"
               " '2026-12-12T00:00:00+00:00')")
    db.commit()
    results = [{"arxiv_id": "1111.11111", "state": "integrated"}]
    page = ui.solve_acquisition_html(db, results, "q")
    db.close()
    assert "Completed enrichment" in page and "Partial enrichment" not in page
    assert "2/2 chunks" in page and "5 claims" in page


@pytest.mark.parametrize("mode", ["solve", "reason"])
def test_unavailable_model_still_shows_retrieval(tmp_path, monkeypatch, mode):
    db_path = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "LLM_URL", "http://127.0.0.1:1/api/chat")

    def boom(*a, **k):
        raise kg.ExtractionError("LLM_UNAVAILABLE:test")

    monkeypatch.setattr(kg, mode, boom)
    httpd, base = serve(db_path)
    try:
        status, page = post(base + "/ask", [("q", "FlashAttention tiling"), ("mode", mode)])
        assert status == 503 and "Local model unavailable" in page
        if mode == "solve":
            assert "Supporting evidence" in page and 'id="sev0"' in page
            assert "Insufficient evidence" in page
        else:
            assert "No synthesis was produced" in page and 'id="ev0"' in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_multipart_all_preserves_repeated_fields():
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"acquire\"\r\n\r\n"
            f"2402.02750\r\n--{boundary}\r\nContent-Disposition: form-data;"
            f" name=\"acquire\"\r\n\r\n2309.06180\r\n--{boundary}--\r\n").encode()
    fields = ui.multipart_all(f"multipart/form-data; boundary={boundary}", body)
    assert [v for _, v in fields["acquire"]] == [b"2402.02750", b"2309.06180"]
    assert ui.multipart_parts(f"multipart/form-data; boundary={boundary}",
                              body)["acquire"][1] == b"2309.06180"
