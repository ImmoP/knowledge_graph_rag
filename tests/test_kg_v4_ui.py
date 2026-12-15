"""KG-04 checks: upload validation, citation-to-evidence binding, and no fabrication in the UI.

The HTTP layer is exercised in-process over a temp copy of the graph; GLiNER2 and the local
model are the same stand-ins the KG-02/KG-03 tests use (an HTTP peer speaking the frozen
contract), never the live services.
"""
import http.server
import json
import re
import subprocess
import threading
import urllib.request
import uuid

import pytest

import kg
import ui

# Tests that build over the admitted corpus skip when it is absent (it is not published).
requires_corpus = pytest.mark.skipif(not kg.corpus_available(), reason=kg.CORPUS_REQUIRED)


def seed_corpus(monkeypatch, tmp_path):
    """Copy the admitted corpus into the test's data dir (it is unpublished, so may be absent)."""
    for doc in kg.DOCS.values():
        for key in ("text", "candidates", "views"):
            rel = doc.get(key)
            if not rel:
                continue
            target = tmp_path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(kg.data_file(rel).read_bytes())
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)


def build(tmp_path, monkeypatch):
    seed_corpus(monkeypatch, tmp_path)
    db = kg.connect(tmp_path / "kg.sqlite3")
    for sid in ("R030", "X001", "X002"):
        kg.ingest(db, sid, "2026-12-12T00:00:00+00:00")
    db.close()


# ---------------------------------------------------------------- upload validation

def test_upload_validation_rejects_before_any_work():
    with pytest.raises(ValueError, match="only .pdf"):
        ui.validate_upload("notes.txt", b"%PDF-1.4 ...")
    with pytest.raises(ValueError, match="empty"):
        ui.validate_upload("a.pdf", b"")
    with pytest.raises(ValueError, match="not a PDF"):
        ui.validate_upload("a.pdf", b"<html>not a pdf</html>")
    with pytest.raises(ValueError, match="larger than"):
        ui.validate_upload("a.pdf", b"%PDF-" + b"0" * ui.MAX_UPLOAD)
    assert ui.validate_upload("a.PDF", b"%PDF-1.7 bytes") is None


def test_multipart_parsing_keeps_filename_and_bytes():
    boundary = uuid.uuid4().hex
    payload = b"%PDF-1.7\nbody\x00\xff"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\";"
            f" filename=\"p.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode() + \
        payload + f"\r\n--{boundary}--\r\n".encode()
    fields = ui.multipart_parts(f"multipart/form-data; boundary={boundary}", body)
    assert fields["file"] == ("p.pdf", payload)
    with pytest.raises(ValueError, match="multipart"):
        ui.multipart_parts("application/json", b"{}")


# ---------------------------------------------------------------- citation binding

@requires_corpus
def test_citation_links_only_to_retrieved_evidence_and_states_what_that_means(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    db = kg.connect(tmp_path / "kg.sqlite3")
    ev = kg.Evidence("R030", 10, 20, "loss aversion is real", "sentence")
    result = {"question": "q", "evidence": [ev], "status": "OK",
              "answer": f"Claim {ev.cite()} and bogus [R030:999-1000].",
              "valid_citations": [("R030", 10, 20)],
              "invalid_citations": [("R030", 999, 1000)], "seeds": []}
    page = ui.answer_html(db, result, "q")
    assert 'href="#ev0"' in page                       # the retrieved span is inspectable
    assert "[R030:999-1000]" in page and 'href="#ev1"' not in page
    assert "10–20" in page
    assert "not proof that the passage entails the sentence" in page.replace("It is \n", "It is ")
    assert "confirmed scientific fact" in page


@requires_corpus
def test_unverifiable_citation_is_marked_not_linked(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    db = kg.connect(tmp_path / "kg.sqlite3")
    ev = kg.Evidence("R030", 0, 5, "hello", "sentence")
    page = ui.answer_html(db, {"question": "q", "evidence": [ev], "status": "OK",
                               "answer": "x [R030:0-5] y [Z:1-2]", "raw": "",
                               "valid_citations": [("R030", 0, 5)],
                               "invalid_citations": [("Z", 1, 2)], "seeds": []}, "q")
    assert "UNVERIFIED CITATION" in page               # kg.py already rewrote the answer
    assert "retrieved · not cited" not in page


@requires_corpus
def test_no_evidence_page_asserts_nothing(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    db = kg.connect(tmp_path / "kg.sqlite3")
    page = ui.answer_html(db, {"question": "q", "evidence": [], "answer": None,
                               "status": "NO_EVIDENCE", "detail": "no passage matched"}, "q")
    assert "Insufficient evidence" in page and "No model call was made" in page
    assert "<pre>None</pre>" not in page


# ---------------------------------------------------------------- live HTTP layer

class Llm:
    """Frozen-endpoint stand-in: cites the first passage it is given, then invents one."""

    def __init__(self):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"models": [{"name": kg.LLM_MODEL}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = prompt["messages"][-1]["content"]
                first = re.search(r'<passage id="([^"]+)"', text).group(1)
                answer = f"ANSWER: The passages say so [{first}]. Also [{outer.fake_cite}]."
                body = json.dumps({"message": {"content": answer}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.fake_cite = "R030:1-2"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/chat"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def serve(db_path):
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(db_path)})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(url, fields):
    boundary = uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data;"
                      f" name=\"{name}\"\r\n\r\n{value}\r\n".encode())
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


@requires_corpus
def test_pages_render_over_the_real_graph(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        status, page = get(base + "/")
        assert status == 200
        for expected in ("OPT: Open Pre-trained Transformer", "The Pile", "Graph statistics",
                         "Service availability", "Add a paper", "Ask a question"):
            assert expected in page
        assert "mentions</th>" in page and "UNVERIFIED_EXTRACTED" in page
        status, page = get(base + "/search?q=the+pile")
        assert status == 200 and "TRAINED_ON" in page and 'href="/search?q=' in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_missing_database_is_reported_not_created(tmp_path):
    missing = tmp_path / "absent.sqlite3"
    assert ui.db_status(str(missing))["ok"] is False
    httpd, base = serve(missing)
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            get(base + "/")
        assert exc.value.code == 500
        assert "Graph file not found" in exc.value.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert not missing.exists()


@requires_corpus
def test_unavailable_services_render_their_error(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "GLINER_ENDPOINT", "http://127.0.0.1:1/extract")
    monkeypatch.setattr(kg, "LLM_URL", "http://127.0.0.1:1/api/chat")
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        _, page = get(base + "/")
        # GLiNER2 and the LLM are down; the semantic index is absent on this graph (KG-08)
        # and says so; the SQLite graph itself is available.
        assert page.count('class="svc unavailable"') == 3
        assert "Semantic index" in page and "no embeddings yet" in page
        assert page.count('class="svc available"') == 1
        status, page = post(base + "/ask", {"q": "What connects The Pile and GPT-3?"})
        assert status == 503 and "Local model unavailable" in page
        assert 'id="ev0"' in page                      # retrieval still shown
        status, page = post(base + "/ingest", {"file": "not a pdf"})
        assert status == 400 and "Upload rejected" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


@requires_corpus
def test_answer_page_binds_every_citation_to_verbatim_evidence(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    db_path = tmp_path / "kg.sqlite3"
    with Llm() as llm:
        monkeypatch.setattr(kg, "LLM_URL", llm.url)
        httpd, base = serve(db_path)
        try:
            status, page = post(base + "/ask", {"q": "What was The Pile trained on?"})
            assert status == 200
            assert "UNVERIFIED CITATION" in page       # invented span was not presented as real
            assert "unverified, replaced with" in page
            spans = [(int(s), int(e2)) for s, e2 in
                     re.findall(r"canonical offsets <b>(\d+)–(\d+)</b>", page)]
            assert spans
            db = kg.connect(db_path)
            try:
                texts = {pid: kg.paper_text(path) for pid, path in
                         db.execute("SELECT paper_id, canonical_path FROM papers")}
            finally:
                db.close()
            shown = page.split('class="card" id="ev0"')[1]
            paper = re.search(r"<code>(.+?)</code>", shown).group(1)
            start = spans[0][0]
            raw = re.search(r"<pre>(.*?)</pre>", shown, re.S).group(1)
            import html as h
            assert h.unescape(raw).strip() == texts[paper][start:spans[0][1]].strip()
        finally:
            httpd.shutdown()
            httpd.server_close()


@requires_corpus
def test_failed_ingest_leaves_the_graph_unchanged(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "GLINER_ENDPOINT", "http://127.0.0.1:1/extract")
    ps = tmp_path / "p.ps"
    ps.write_text("/Times-Roman findfont 11 scalefont setfont\n"
                  "72 720 moveto (We train BERT on GLUE.) show\nshowpage\n")
    pdf = tmp_path / "p.pdf"
    subprocess.run(["ps2pdf", str(ps), str(pdf)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    db = kg.connect(tmp_path / "kg.sqlite3")
    before = ui.paper_rows(db)
    db.close()

    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        # post() sends text fields only; a real upload path is covered through ui.ingest_pdf
        boundary = uuid.uuid4().hex
        body = ((f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\";"
                 f" filename=\"p.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode()
                + pdf.read_bytes() + f"\r\n--{boundary}--\r\n".encode())
        request = urllib.request.Request(
            base + "/ingest", data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            urllib.request.urlopen(request)
        except urllib.error.HTTPError as exc:
            exc.read()
        else:
            raise AssertionError("extraction failure must not return 200")
    finally:
        httpd.shutdown()
        httpd.server_close()
    db = kg.connect(tmp_path / "kg.sqlite3")
    try:
        assert ui.paper_rows(db) == before
    finally:
        db.close()
