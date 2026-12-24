"""KG-07 interface checks: the queue panel, its controls, and non-blocking ingestion.

Same in-process HTTP layer and model stand-in as the KG-04 tests.
"""
import json
import re
import threading
import urllib.error
import urllib.request
import uuid

import kg
import ui

TEXT = ("FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU. "
        "We compare against a standard attention implementation.")
CLAIM = {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per "
                     "A100 GPU."}


def build(tmp_path, monkeypatch, chunks=None):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention-2", 0, 16, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    db.close()
    if chunks:
        monkeypatch.setattr(kg, "chunks", lambda text: chunks)
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: json.dumps({"claims": [CLAIM]}))


def serve(db_path):
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(db_path)})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def request(url, fields=None):
    if fields is None:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read().decode()
    boundary = uuid.uuid4().hex
    body = b"".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                    f"{v}\r\n".encode() for k, v in fields.items())
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def test_a_paper_is_listed_and_searchable_before_its_claims_exist(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        _, page = request(base + "/")
        assert "<code>P</code>" in page and "ingested · text only" in page
        assert "not scheduled" in page and "Schedule" in page
        db = kg.connect(tmp_path / "kg.sqlite3", migrate=False)
        try:
            hits, _ = kg.fts_match(db, ["training", "speed"], 5)
        finally:
            db.close()
        assert hits, "the paper is searchable before a single claim exists"
        _, page = request(base + "/claims?paper=P")
        assert "not scheduled" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_library_and_evidence_use_verified_titles_and_dates(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    db = kg.connect(tmp_path / "kg.sqlite3")
    db.execute("UPDATE papers SET title='Published in a journal', ingested_at='unknown'")
    title = "A verified title: " + "Long publication subtitle " * 5 + "and conclusion"
    db.execute("INSERT INTO acquisitions (arxiv_id, paper_id, title, state, discovered_at, updated_at)"
               " VALUES ('2301.00001','P',?,'integrated','2025','2025')", (title,))
    library = ui.papers_html(ui.paper_rows(db))
    assert title in library and "Date unavailable" in library and "2025" not in library
    ev = kg.Evidence("P", 0, 7, "  A\n B ", "sentence")
    page = ui.answer_html(db, {"status": "OK", "evidence": [ev], "answer": ev.cite()}, "q")
    assert title in page and ev.text in page
    db.execute("UPDATE acquisitions SET state='downloaded', paper_id=NULL")
    assert 'data-selected="1">' in ui.discovery_html(db)
    assert "<strong>P</strong>" in ui.papers_html(ui.paper_rows(db))
    db.close()


def test_the_controls_move_the_queue_and_nothing_else(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    httpd, base = serve(tmp_path / "kg.sqlite3")
    db = None
    try:
        status, page = request(base + "/claims", {"paper": "P", "action": "enqueue"})
        assert status == 200 and "Scheduled <code>P</code>" in page
        db = kg.connect(tmp_path / "kg.sqlite3", migrate=False)
        assert db.execute("SELECT status FROM claim_runs").fetchone()[0] == "PENDING"

        _, page = request(base + "/claims", {"paper": "P", "action": "pause"})
        assert "Paused <code>P</code>" in page
        assert db.execute("SELECT status FROM claim_runs").fetchone()[0] == "PAUSED"
        assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 0, \
            "pausing is a queue action, not an extraction"
        db.close()

        # A paused paper is not extracted by the "next chunk" control.
        _, page = request(base + "/claims", {"paper": "P", "action": "next"})
        assert "not in the queue right now" in page

        request(base + "/claims", {"paper": "P", "action": "resume"})
        _, page = request(base + "/claims", {"paper": "P", "action": "next"})
        assert "COMPLETE" in page, page[-400:]
        db = kg.connect(tmp_path / "kg.sqlite3", migrate=False)
        assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 1
    finally:
        if db:
            db.close()
        httpd.shutdown()
        httpd.server_close()


def test_progress_is_reported_per_paper_and_for_the_whole_corpus(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.enqueue_papers(db, ["P"])
    kg.worker_step(db)
    db.close()
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        _, page = request(base + "/")
        assert "Corpus enrichment" in page
        assert "1 of 2 chunks processed (50%)" in page
        assert re.search(r"PENDING</b> 1/2 chunks · 0 rejected", page)
        _, page = request(base + "/claims?paper=P")
        assert "1/2 chunks" in page and "Extract next chunk" in page
    finally:
        httpd.shutdown()
        httpd.server_close()
