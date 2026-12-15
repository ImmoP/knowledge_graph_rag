"""KG-02 checks: PDF ingestion, duplicate handling, atomic failure, offset validation.

The GLiNER server is a local test double that speaks the frozen contract
({"text"} -> {"entities": {label: [...]}}, local Python character offsets).
Real extraction is not replaced in production; only the HTTP peer is.
"""
import http.server
import json
import re
import subprocess
import threading

import pytest

import kg

SYNTHETIC = """\
Ingestion mechanics are exercised on a synthetic paper.

We train BERT on GLUE and report F1. BERT uses attention, and BERT was trained with AdamW.
The Pile is a dataset, and the Pile was evaluated on perplexity.
"""

TERMS = (("method", "BERT"), ("dataset", "GLUE"), ("metric", "F1"),
         ("method", "AdamW"), ("dataset", "The Pile"), ("metric", "perplexity"))


class Stub:
    """Frozen-contract server: exact substrings of the chunk, at their true local offsets."""

    def __init__(self):
        self.mode = "ok"
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = body["text"]
                payload = {"method": [], "dataset": [], "task": [], "metric": []}
                if outer.mode == "labels":
                    payload = {"method": [], "dataset": [], "task": [], "other": []}
                for label, term in TERMS:
                    for m in re.finditer(re.escape(term), text):
                        start, end = m.start(), m.end()
                        if outer.mode == "shifted":
                            start, end = start + 1, end + 1
                        if outer.mode in ("ok", "shifted", "lowconf"):
                            payload[label].append({"text": term, "confidence": 0.9,
                                                   "start": start, "end": end})
                if outer.mode == "lowconf":
                    payload["method"] = [{"text": "BERT", "confidence": 0.4,
                                          "start": text.find("BERT"), "end": text.find("BERT") + 4}]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                body = json.dumps({"entities": payload}).encode()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """Ingested PDFs and canonical texts stay in the test's temp dir, not the repository."""
    for doc in kg.DOCS.values():
        for key in ("text", "candidates", "views"):
            rel = doc.get(key)
            if not rel:
                continue
            target = tmp_path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(kg.data_file(rel).read_bytes())
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def stub(monkeypatch):
    with Stub() as server:
        monkeypatch.setattr(kg, "GLINER_ENDPOINT",
                            f"http://127.0.0.1:{server.server.server_port}/extract")
        yield server


@pytest.fixture
def pdf(tmp_path):
    """A real PDF with a real text layer, built with the installed ghostscript."""
    ps = tmp_path / "paper.ps"
    lines = SYNTHETIC.strip().splitlines()
    body = "\n".join(f"72 {720 - i * 18} moveto ({line}) show"
                     for i, line in enumerate(lines)).replace("(", "(").replace(")", ")")
    ps.write_text("/Times-Roman findfont 11 scalefont setfont\n"
                  f"{body}\nshowpage\n", encoding="utf-8")
    out = tmp_path / "paper.pdf"
    subprocess.run(["ps2pdf", str(ps), str(out)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out


def counts(db):
    return tuple(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                 for t in ("papers", "entities", "mentions", "relations"))


def test_pdf_ingestion_binds_every_mention_to_canonical_text(stub, pdf, store):
    db = kg.connect(store / "kg.sqlite3")
    result = kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")

    assert result["status"] == "INGESTED" and result["changed"] is True
    assert result["mentions"] > 0
    row = db.execute("SELECT canonical_path, pdf_sha256, pdf_path, provenance, extraction"
                     " FROM papers").fetchone()
    text = (store / row[0]).read_text(encoding="utf-8")
    assert text == kg.canonical_text(pdf)[0]          # stored exactly as extracted
    assert "BERT uses attention" in text and "The Pile is a dataset" in text
    assert row[1] and (store / row[2]).read_bytes() == pdf.read_bytes()
    assert json.loads(row[3])["model"]["repository"] == "fastino/gliner2.5-base-v1"
    assert json.loads(row[3])["verifier"] == "DISABLED"
    assert row[4] == kg.DOC_EXTRACTION

    for paper, surface, start, end, conf in db.execute(
            "SELECT paper_id, surface, start, end, confidence FROM mentions"):
        assert text[start:end] == surface
        assert conf == 0.9
    # overlapping chunks must not duplicate a mention
    spans = db.execute("SELECT start, end, type FROM mentions").fetchall()
    assert len(spans) == len(set(spans))
    assert {r[0] for r in db.execute("SELECT DISTINCT surface FROM mentions")} >= {"BERT", "GLUE"}


def test_second_import_of_same_pdf_changes_nothing(stub, pdf, tmp_path):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    before = counts(db)
    again = kg.ingest_pdf(db, pdf, "2026-12-12T01:00:00+00:00")
    assert again["status"] == "DUPLICATE_PDF" and again["changed"] is False
    assert counts(db) == before


@pytest.mark.skipif(not kg.corpus_available(), reason=kg.CORPUS_REQUIRED)
def test_failure_leaves_no_partial_paper(stub, pdf, tmp_path, monkeypatch):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.ingest(db, "R030", "2026-12-12T00:00:00+00:00")
    before = counts(db)

    stub.mode = "shifted"           # every offset is off by one: nothing validates
    with pytest.raises(kg.ExtractionError, match="NO_ENTITIES_EXTRACTED"):
        kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    assert counts(db) == before

    stub.mode = "lowconf"           # contract says >= 0.75
    with pytest.raises(kg.ExtractionError, match="BELOW_FLOOR"):
        kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")

    stub.mode = "labels"            # a different label set is a different contract
    with pytest.raises(kg.ExtractionError, match="LABEL_SET_CHANGED"):
        kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    assert counts(db) == before


def test_unreachable_server_names_the_operator_command(pdf, tmp_path, monkeypatch):
    db = kg.connect(tmp_path / "kg.sqlite3")
    monkeypatch.setattr(kg, "GLINER_ENDPOINT", "http://127.0.0.1:1/extract")
    with pytest.raises(kg.ExtractionError) as exc:
        kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    assert "gliner_server.py" in str(exc.value)          # the local server, one command
    assert ".venv-gliner" in str(exc.value) or "KG_GLINER_PYTHON" in str(exc.value)
    monkeypatch.setattr(kg, "GLINER_ENDPOINT", "http://192.0.2.10:8001/extract")
    with pytest.raises(kg.ExtractionError) as exc:
        kg.ingest_pdf(db, pdf, "2026-12-12T00:00:00+00:00")
    assert "192.0.2.10:8001" in str(exc.value)           # names the unreachable endpoint
    assert kg.GLINER_LOCAL_ENDPOINT in str(exc.value)    # and the local alternative
    assert counts(db) == (0, 0, 0, 0)


def test_chunks_follow_the_frozen_geometry():
    text = " ".join(f"w{i}" for i in range(1000))
    spans = kg.chunks(text)
    assert [len(text[s:e].split()) for s, e in spans] == [384, 384, 360]
    assert spans[1][0] == text.index("w320 ")
    assert kg.chunks("") == []


def test_paper_identity_prefers_the_arxiv_stamp():
    assert kg.paper_identity("a" * 64, "header\narXiv:2402.01306v1 [cs.LG] 1 Feb 2024\n") == "ARXIV:2402.01306"
    assert kg.paper_identity("b" * 64, "no stamp here") == "PDF:" + "b" * 16
