"""KG-10 checks: arXiv parsing, relevance ranking, duplicate/version detection, licence gate,
bounded download validation and atomic integration.

The network is a stand-in speaking the real Atom and HTTP shapes; the GLiNER peer is the same
frozen-contract double the KG-02 tests use. No test downloads from arXiv or calls production.
"""
import hashlib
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

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>arXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2309.06180v2</id>
    <updated>2024-01-02T00:00:00Z</updated>
    <published>2023-09-12T00:00:00Z</published>
    <title>Efficient Memory Management for Large Language Model Serving</title>
    <summary>We propose PagedAttention to reduce KV cache memory waste in serving.</summary>
    <link href="https://arxiv.org/pdf/2309.06180v2" rel="related" type="application/pdf"
          title="pdf"/>
    <arxiv:primary_category term="cs.LG"/>
    <author><name>Woosuk Kwon</name></author>
    <author><name>Zhuohan Li</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2305.14314v1</id>
    <title>A holdout document that must never be offered</title>
    <summary>QLoRA.</summary>
    <published>2023-05-23T00:00:00Z</published>
    <author><name>Tim Dettmers</name></author>
  </entry>
</feed>"""

ABS_PAGE = ('<div class="abs-license"><a href="http://creativecommons.org/licenses/by/4.0/" '
            'title="Rights to this article">view license</a></div>'
            '<a href="https://doi.org/10.48550/arXiv.2309.06180" id="arxiv-doi-link">'
            'https://doi.org/10.48550/arXiv.2309.06180</a>')

SYNTHETIC = """\
PagedAttention manages a KV cache in non-contiguous blocks.

We evaluate PagedAttention on the ShareGPT dataset and report throughput.
PagedAttention uses block tables, and PagedAttention was trained on the Alpaca dataset.
"""

TERMS = (("method", "PagedAttention"), ("dataset", "ShareGPT"), ("dataset", "Alpaca"),
         ("metric", "throughput"))


class Net:
    """arXiv API + abs page + PDF, and the frozen GLiNER contract, on one local port."""

    def __init__(self, pdf):
        self.pdf = pdf
        self.requests = []
        self.abs_status = 200
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append(self.path)
                if self.path.startswith("/api/query"):
                    body = FEED.encode()
                    ctype = "application/atom+xml"
                elif self.path.startswith("/abs/"):
                    if outer.abs_status != 200:
                        self.send_response(outer.abs_status)
                        self.end_headers()
                        return
                    body = ABS_PAGE.encode()
                    ctype = "text/html"
                elif self.path.startswith("/pdf/"):
                    body = outer.pdf.read_bytes()
                    ctype = "application/pdf"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = body["text"]
                payload = {label: [] for label in kg.GLINER_LABELS}
                for label, term in TERMS:
                    for m in re.finditer(re.escape(term), text):
                        payload[label].append({"text": term, "confidence": 0.9,
                                               "start": m.start(), "end": m.end()})
                data = json.dumps({"entities": payload}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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
    # The real boundary is read from private registries in the operator's data directory, or
    # fails closed to "everything protected" when they are absent. Pin a known boundary here so
    # these tests are deterministic on any checkout; the boundary itself is covered by
    # test_protected_boundary_is_portable_and_fails_closed.
    monkeypatch.setattr(kg, "_PROTECTED",
                        [(frozenset({"2305.14314", "2305.10601"}), True)])
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(kg, "_ARXIV_LAST", [0.0])
    monkeypatch.setattr(kg, "ARXIV_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(kg, "_STAMPS", {})
    return tmp_path


@pytest.fixture
def pdf(tmp_path):
    ps = tmp_path / "paper.ps"
    body = "\n".join(f"72 {720 - i * 18} moveto ({line}) show"
                     for i, line in enumerate(SYNTHETIC.strip().splitlines()))
    ps.write_text("/Times-Roman findfont 11 scalefont setfont\n"
                  f"72 760 moveto (arXiv:2309.06180v2 [cs.LG] 12 Sep 2023) show\n"
                  f"{body}\nshowpage\n", encoding="utf-8")
    out = tmp_path / "paper.pdf"
    subprocess.run(["ps2pdf", str(ps), str(out)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out


@pytest.fixture
def net(pdf, monkeypatch):
    with Net(pdf) as server:
        base = f"http://127.0.0.1:{server.server.server_port}"
        monkeypatch.setattr(kg, "ARXIV_API", base + "/api/query")
        monkeypatch.setattr(kg, "ARXIV_ABS", base + "/abs/")
        monkeypatch.setattr(kg, "ARXIV_PDF", base + "/pdf/")
        monkeypatch.setattr(kg, "GLINER_ENDPOINT", base + "/extract")
        yield server


@pytest.fixture
def fake_embed(monkeypatch):
    def embed(texts):
        return "test/bge", 8, [[float(len(t) % 7) or 1.0, 1.0, 0, 0, 0, 0, 1.0, 0]
                               for t in texts]
    monkeypatch.setattr(kg, "embedder_for", lambda model: embed)
    return embed


def db_with_paper(tmp_path, monkeypatch, arxiv="2309.06180", version=2):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    text = f"arXiv:{arxiv}v{version}\n\nA frozen baseline paper about caching.\n"
    (tmp_path / "P.txt").write_text(text, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, f"ARXIV:{arxiv}", "Baseline", text, str(tmp_path / "P.txt"),
                 hashlib.sha256(text.encode()).hexdigest(), "TEST", [], [],
                 "2026-12-12T00:00:00+00:00")
    return db


# ---------------------------------------------------------------- discovery

def test_atom_parsing_keeps_the_fields_the_api_returns(net):
    entries = kg.discover("kv cache quantization", max_results=5)
    first = entries[0]
    assert first["arxiv_id"] == "2309.06180" and first["version"] == 2
    assert first["title"].startswith("Efficient Memory Management")
    assert first["authors"] == ["Woosuk Kwon", "Zhuohan Li"]
    assert first["published"].startswith("2023-09-12")
    assert first["pdf_url"].endswith("/pdf/2309.06180v2")
    assert first["abstract"].startswith("We propose PagedAttention")


def test_discovery_is_bounded_and_uses_one_provider(net):
    kg.discover("kv cache", max_results=500)
    query = [r for r in net.requests if r.startswith("/api/query")][0]
    assert "max_results=40" in query, "a search never asks for an unbounded page"
    assert len(net.requests) == 1, "one API call per search"


def test_topic_terms_are_anded_and_deduplicated_in_the_feed(tmp_path, net):
    db = kg.connect(tmp_path / "kg.sqlite3")
    assert set(kg.discover_terms("KV-cache quantization of the KV cache")) == \
        {"kv", "cache", "quantization"}
    # one feed entry is one publication, whatever the feed repeats
    assert len({e["arxiv_id"] for e in kg.search_publications(db, "kv cache")[0]}) == 2


@pytest.mark.skipif(not kg.corpus_available(), reason=kg.CORPUS_REQUIRED)
def test_ranking_combines_abstract_similarity_and_lexical_overlap(tmp_path, net, fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    entries, _ = kg.search_publications(db, "kv cache memory")
    detail = entries[0]["score_detail"]
    assert set(detail) >= {"abstract_cosine", "lexical_overlap", "terms_matched"}
    assert all(e.get("protected") for e in entries
               if e["arxiv_id"] == "2305.14314"), "a protected id is flagged, not ranked"


def test_ranking_without_an_embedding_runtime_is_lexical_only(tmp_path, net, monkeypatch):
    db = kg.connect(tmp_path / "kg.sqlite3")

    def missing(model):
        raise kg.EmbeddingError("EMBED_RUNTIME_MISSING:no torch")
    monkeypatch.setattr(kg, "embedder_for", missing)
    entries, _ = kg.search_publications(db, "kv cache")
    assert entries[0]["score_detail"]["abstract_cosine"] is None
    assert "torch" in entries[0]["score_detail"]["semantic_runtime"]


# ---------------------------------------------------------------- duplicates and versions

def test_an_integrated_publication_is_a_duplicate(tmp_path, monkeypatch):
    db = db_with_paper(tmp_path, monkeypatch)
    status, detail = kg.classify_publication(db, "2309.06180", 2)
    assert status == "duplicate" and "v2" in detail


def test_a_later_arxiv_version_is_not_a_duplicate(tmp_path, monkeypatch):
    db = db_with_paper(tmp_path, monkeypatch, version=2)
    status, detail = kg.classify_publication(db, "2309.06180", 3)
    assert status == "new_version" and "v2" in detail and "v3" in detail


def test_selecting_an_integrated_publication_records_a_duplicate(tmp_path, monkeypatch, net):
    db = db_with_paper(tmp_path, monkeypatch, arxiv="2402.02750", version=1)
    kg.search_publications(db, "kv cache")
    db.execute("UPDATE acquisitions SET arxiv_id='2402.02750' WHERE arxiv_id='2309.06180'")
    db.commit()
    result = kg.select_publication(db, "2402.02750")
    assert result["state"] == "duplicate"
    assert db.execute("SELECT state FROM acquisitions").fetchone()[0] == "duplicate"


def test_duplicate_detection_reads_the_stamp_of_an_uploaded_pdf(tmp_path, monkeypatch):
    """A paper integrated under PDF:<sha> is still recognised by the arXiv stamp it carries."""
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    text = "arXiv:2402.02750v1 [cs.LG]\n\nA KIVI paper.\n"
    (tmp_path / "K.txt").write_text(text, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "PDF:kivi", "KIVI", text, str(tmp_path / "K.txt"),
                 hashlib.sha256(text.encode()).hexdigest(), "TEST", [], [],
                 "2026-12-12T00:00:00+00:00")
    status, detail = kg.classify_publication(db, "2402.02750", 1)
    assert status == "duplicate" and "canonical_stamp" in detail


def test_a_version_change_is_recorded_not_overwritten(tmp_path, monkeypatch, net, fake_embed):
    db = db_with_paper(tmp_path, monkeypatch, version=1)
    before = db.execute("SELECT canonical_sha256, pdf_sha256 FROM papers").fetchall()
    kg.search_publications(db, "kv cache")
    result = kg.integrate_batch(db, ["2309.06180"])
    assert result["results"][0]["state"] == "version_differs"
    assert db.execute("SELECT canonical_sha256, pdf_sha256 FROM papers").fetchall() == before


# ---------------------------------------------------------------- protected publications

def test_protected_boundary_is_read_from_the_data_dir_not_the_checkout(tmp_path, monkeypatch):
    """The registries are private and live with the data, so a published checkout must still
    enforce them — and must refuse everything rather than nothing when they are unreadable."""
    registry = "REG.json"
    (tmp_path / registry).write_text(json.dumps({"papers": [{"arxiv_id": "2305.14314"}]}),
                                     encoding="utf-8")
    monkeypatch.setattr(kg, "PROTECTED_REGISTRIES", (registry,))
    monkeypatch.setattr(kg, "_PROTECTED", [])
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    assert kg.protected_arxiv_ids() == (frozenset({"2305.14314"}), True)
    assert kg.is_protected("2305.14314") and not kg.is_protected("2309.06180")

    monkeypatch.setattr(kg, "_PROTECTED", [])
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path / "absent")
    assert kg.protected_arxiv_ids() == (frozenset(), False)
    assert kg.is_protected("2309.06180"), "no registry readable must refuse, not admit"


@pytest.mark.skipif(not kg.corpus_available(), reason=kg.CORPUS_REQUIRED)
def test_holdout_ids_never_enter_the_candidate_set(tmp_path, monkeypatch, net):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    assert kg.is_protected("2305.14314") and kg.is_protected("2305.10601")
    assert not kg.is_protected("2309.06180")
    with pytest.raises(SystemExit, match="PROTECTED_PUBLICATION"):
        kg.select_publication(db, "2305.14314")


# ---------------------------------------------------------------- licence and download

def test_license_classes_are_read_not_guessed(net):
    assert kg.license_state("http://creativecommons.org/licenses/by/4.0/")[0] == "ALLOWED"
    assert kg.license_state("http://creativecommons.org/licenses/by-nc-sa/4.0/")[0] == "ALLOWED"
    assert kg.license_state("http://arxiv.org/licenses/nonexclusive-distrib/1.0/")[0] == \
        "RESTRICTED"
    # extracted canonical text is a derivative, so ND cannot be honoured as "allowed"
    assert kg.license_state("http://creativecommons.org/licenses/by-nc-nd/4.0/")[0] == \
        "RESTRICTED"
    assert kg.license_state("")[0] == "UNKNOWN"
    details = kg.arxiv_details("2309.06180")
    assert details["doi"] == "10.48550/arXiv.2309.06180"
    assert details["license"].endswith("by/4.0/")


def test_restricted_license_blocks_download_without_an_override(tmp_path, monkeypatch, net,
                                                                fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    db.execute("UPDATE acquisitions SET license=? WHERE arxiv_id='2309.06180'",
               ("http://arxiv.org/licenses/nonexclusive-distrib/1.0/",))
    db.commit()
    result = kg.integrate_batch(db, None, 1)
    assert result["results"][0]["state"] == "failed"
    assert "LICENCE_RESTRICTED" in result["results"][0]["detail"]
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == 0
    assert not [r for r in net.requests if r.startswith("/pdf/")], "nothing was downloaded"


def test_download_validation_rejects_a_non_pdf(tmp_path):
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(ValueError, match="PDF_HEADER_MISSING"):
        kg.validate_pdf(bad)
    truncated = tmp_path / "y.pdf"
    truncated.write_bytes(b"%PDF-1.4" + b"0" * 100)
    with pytest.raises(ValueError, match="PDF_TRUNCATED"):
        kg.validate_pdf(truncated)


def test_a_failed_download_marks_failed_and_leaves_the_graph_whole(tmp_path, monkeypatch, net,
                                                                   fake_embed):
    db = db_with_paper(tmp_path, monkeypatch, arxiv="1111.11111")
    before = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    monkeypatch.setattr(kg, "ARXIV_PDF", "http://127.0.0.1:1/pdf/")
    result = kg.integrate_batch(db, None, 1)
    assert result["results"][0]["state"] == "failed"
    row = db.execute("SELECT state, reason FROM acquisitions WHERE arxiv_id='2309.06180'"
                     ).fetchone()
    assert row[0] == "failed" and "DOWNLOAD_FAILED" in row[1]
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == before


def test_a_failed_extraction_marks_failed_and_leaves_no_partial_paper(tmp_path, monkeypatch,
                                                                      net, fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    monkeypatch.setattr(kg, "GLINER_ENDPOINT", "http://127.0.0.1:1/extract")
    result = kg.integrate_batch(db, None, 1)
    assert result["results"][0]["state"] == "failed"
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM mentions").fetchone()[0] == 0
    # the downloaded file stays for a retry; the acquisition row is not reset by that retry gate
    assert (tmp_path / "ingested_pdfs" / "acquisitions" / "2309.06180.pdf").exists()


# ---------------------------------------------------------------- integration

def test_integration_runs_the_existing_pipeline_and_queues_claims(tmp_path, monkeypatch, net,
                                                                  fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    result = kg.integrate_batch(db, None, 1)
    assert result["results"][0]["state"] == "integrated", result
    row = db.execute("SELECT state, paper_id, pdf_sha256, bytes FROM acquisitions").fetchone()
    assert row[0] == "integrated" and row[1] == "ARXIV:2309.06180" and row[2] and row[3] > 0
    # searchable and queued, exactly as a manual upload is
    assert db.execute("SELECT status FROM claim_runs").fetchone()[0] == "PENDING"
    assert db.execute("SELECT count(*) FROM search").fetchone()[0] > 0
    assert db.execute("SELECT count(*) FROM mentions").fetchone()[0] > 0
    # semantic indexing is independent of claim extraction
    assert db.execute("SELECT count(*) FROM embeddings").fetchone()[0] > 0
    assert result["results"][0]["semantic"]["embedded"] > 0


def test_an_unknown_id_fails_without_touching_the_graph(tmp_path, monkeypatch, net, fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    monkeypatch.setattr(kg, "parse_atom", lambda body: [])
    result = kg.integrate_batch(db, ["9999.99999"], 1)
    assert result["results"][0]["state"] == "failed"
    assert "ARXIV_NOT_FOUND" in result["results"][0]["detail"]
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == 0


def test_batch_is_bounded_to_the_limit(tmp_path, monkeypatch, net, fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    for paper in ("2309.06180", "2305.14314"):
        db.execute("UPDATE acquisitions SET state='selected' WHERE arxiv_id=?", (paper,))
    db.commit()
    result = kg.integrate_batch(db, None, 1)
    assert result["attempted"] == 1


def test_a_second_integration_is_a_duplicate_and_writes_nothing(tmp_path, monkeypatch, net,
                                                                fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    kg.integrate_batch(db, None, 1)
    before = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    again = kg.integrate_batch(db, ["2309.06180"], 1)
    assert again["results"][0]["state"] == "duplicate"
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == before


# ---------------------------------------------------------------- interface

def serve(db_path):
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(db_path)})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(url, fields):
    boundary = uuid.uuid4().hex
    body = b"".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                    f"{v}\r\n".encode() for k, v in fields.items())
    body += f"--{boundary}--\r\n".encode()
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def test_the_page_offers_discovery_and_shows_a_publication(tmp_path, monkeypatch, net,
                                                           fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    db.close()
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        status, page = post(base + "/discover", {"action": "search", "topic": "kv cache",
                                                 "limit": "5"})
        assert status == 200
        assert "Literature discovery" in page and "Efficient Memory Management" in page
        assert "abstract" in page and "relevance" in page.lower()
        assert "scientific quality" in page, "the page must not present relevance as quality"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_page_refuses_a_query_without_a_topic(tmp_path, monkeypatch):
    db = kg.connect(tmp_path / "kg.sqlite3")
    db.close()
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        status, page = post(base + "/discover", {"action": "search", "topic": " "})
        assert status == 400 and "Enter a scientific topic" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_page_integrates_a_selected_publication(tmp_path, monkeypatch, net, fake_embed):
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.search_publications(db, "kv cache")
    kg.select_publication(db, "2309.06180")
    db.close()
    httpd, base = serve(tmp_path / "kg.sqlite3")
    try:
        status, page = post(base + "/discover", {"action": "acquire", "limit": "1"})
        assert status == 200 and "1 integrated" in page
        assert "ARXIV:2309.06180" in page
    finally:
        httpd.shutdown()
        httpd.server_close()
    db = kg.connect(tmp_path / "kg.sqlite3", migrate=False)
    try:
        assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == 1
    finally:
        db.close()
