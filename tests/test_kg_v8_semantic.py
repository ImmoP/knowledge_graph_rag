"""KG-08 checks: persistent embedding index, incremental passes, model isolation, RRF fusion.

The embedder is a deterministic stand-in: no torch, no model download, no network. It maps a
passage to a fixed-length vector from its words, so a test can assert *what* was embedded and
*which* rows a query reaches without depending on a real sentence-transformer.
"""
import hashlib
import math
import re

import pytest

import kg

TEXT = (
    "FlashAttention uses tiling to reduce memory reads and writes between HBM and SRAM. "
    "The boiling point of benzene is 80.1 degrees Celsius at one atmosphere. "
    "FlashAttention-2 improves work partitioning between warps on the GPU. "
    "Preference optimisation can learn from individually labelled desirable outputs."
)

MODEL = "test/bge-small"


def fake_embedder(seen, identity=MODEL):
    """Word-overlap embedding: same vocabulary -> same direction, so queries are testable."""
    def embed(texts):
        seen.extend(texts)
        vectors = []
        for text in texts:
            vector = [0.0] * 64
            for word in re.findall(r"[a-z0-9]+", text.casefold()):
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 64] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return identity, 64, vectors
    return embed


def build(tmp_path, monkeypatch, text=TEXT):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(text, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", text, str(tmp_path / "P.txt"),
                 hashlib.sha256(text.encode()).hexdigest(), "TEST", [], [],
                 "2026-12-12T00:00:00+00:00")
    seen = []
    monkeypatch.setattr(kg, "embedder_for", lambda model: fake_embedder(seen))
    monkeypatch.setitem(kg._EMBEDDERS, MODEL, fake_embedder(seen))
    return db, seen


def embed_all(db, model=MODEL, **kw):
    return kg.index_semantic(db, model=model, log=lambda m: None, **kw)


def rows(db):
    return db.execute("SELECT source_type, paper_id, start, end, model, dim, content_sha256"
                      " FROM embeddings ORDER BY start").fetchall()


def test_index_records_identity_offsets_and_hash(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    result = embed_all(db)
    assert result["embedded"] > 0 and result["remaining"] == 0
    stored = rows(db)
    assert stored and all(r[4] == MODEL and r[5] == 64 for r in stored)
    text = TEXT
    for kind, paper, start, end, model, dim, digest in stored:
        assert paper == "P"
        assert hashlib.sha256(text[start:end].encode()).hexdigest() == digest
        assert text[start:end].strip()          # offsets address real text


def test_a_second_pass_embeds_nothing_and_writes_no_duplicate(tmp_path, monkeypatch):
    db, seen = build(tmp_path, monkeypatch)
    first = embed_all(db)
    assert first["embedded"] == len(seen) > 0
    before = rows(db)
    second = embed_all(db)
    assert second == {"model": MODEL, "embedded": 0, "remaining": 0}
    assert len(seen) == first["embedded"], "unchanged text is not sent to the embedder again"
    assert rows(db) == before


def test_new_content_is_indexed_without_a_rebuild(tmp_path, monkeypatch):
    db, seen = build(tmp_path, monkeypatch)
    embed_all(db)
    before = len(rows(db))
    paragraph = " A newly published paragraph names a quokka calibration protocol."
    (tmp_path / "P.txt").write_text(TEXT + paragraph, encoding="utf-8")
    kg.integrate(db, "P", "Paper", TEXT + paragraph, str(tmp_path / "P.txt"),
                 hashlib.sha256((TEXT + paragraph).encode()).hexdigest(), "TEST", [], [],
                 "2026-12-13T00:00:00+00:00")
    assert len(rows(db)) == 0, "re-integration drops vectors for text that no longer exists"
    added = embed_all(db)
    assert added["embedded"] == before + 1 or added["embedded"] >= before
    assert any("quokka" in text for text in seen)


def test_interrupted_indexing_resumes_at_the_next_batch(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "EMBED_BATCH", 2)
    stop = {"n": 0}

    def flaky(texts):
        stop["n"] += 1
        if stop["n"] == 2:
            raise kg.EmbeddingError("EMBED_PROCESS_EXITED")
        return fake_embedder([])(texts)

    monkeypatch.setattr(kg, "embedder_for", lambda model: flaky)
    first = kg.index_semantic(db, model=MODEL, log=lambda m: None)
    assert first["embedded"] == 2 and first["error"].startswith("EMBED_")
    committed = rows(db)
    assert len(committed) == 2
    monkeypatch.setattr(kg, "embedder_for", lambda model: fake_embedder([]))
    rest = embed_all(db)
    assert rest["remaining"] == 0
    keys = [(r[0], r[2], r[3]) for r in rows(db)]
    assert len(keys) == len(set(keys)), "a resumed pass rewrites no row"
    assert set((r[0], r[2], r[3]) for r in committed) <= set(keys)


def test_models_are_never_mixed(tmp_path, monkeypatch):
    """A second model's rows are added next to the first's; a query uses exactly one identity."""
    db, _ = build(tmp_path, monkeypatch)
    embed_all(db, model=MODEL)
    asked = []
    monkeypatch.setattr(kg, "embedder_for", lambda model: (
        asked.append(model), fake_embedder([], identity="test/other"))[1])
    kg.index_semantic(db, model="test/other", log=lambda m: None)
    assert {r[4] for r in rows(db)} == {MODEL, "test/other"}
    asked.clear()
    monkeypatch.setattr(kg, "EMBED_FLOOR", 0.0)
    kg.semantic_evidence(db, "FlashAttention tiling HBM")
    assert asked == [MODEL], "the query is embedded by the one model the index is served with"
    # A default model with no rows of its own is not a reason to compare two spaces: the index
    # that exists is served, and a query never mixes the two.
    monkeypatch.setattr(kg, "EMBED_MODEL_DEFAULT", "test/absent")
    assert kg.semantic_model(db) == MODEL
    assert all(h.origin == "semantic"
               for h in kg.semantic_evidence(db, "FlashAttention tiling HBM"))


def test_semantic_evidence_cites_canonical_text_and_drops_stale_rows(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    embed_all(db)
    hits = kg.semantic_evidence(db, "boiling point of benzene degrees")
    assert hits
    top = hits[0]
    assert TEXT[top.start:top.end] == top.text
    assert "benzene" in top.text.casefold()
    # A vector whose text no longer matches its offsets is not citable.
    kind, paper, start, end = db.execute(
        "SELECT source_type, paper_id, start, end FROM embeddings"
        " WHERE content_sha256=(SELECT content_sha256 FROM embeddings WHERE start=?)",
        (top.start,)).fetchone()
    with db:
        db.execute("UPDATE embeddings SET content_sha256=? WHERE start=?",
                   ("0" * 64, top.start))
    assert all(h.start != start for h in kg.semantic_evidence(db, "boiling point of benzene"))


def test_semantic_evidence_respects_the_floor(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    embed_all(db)
    monkeypatch.setattr(kg, "EMBED_FLOOR", 1.01)
    assert kg.semantic_evidence(db, "FlashAttention tiling") == []


def test_rrf_prefers_a_passage_both_rankings_found():
    lexical_only = kg.Evidence("P", 20, 30, "y" * 10, "sentence", origin="text")
    both = kg.Evidence("P", 0, 10, "x" * 10, "text", origin="text")
    lexical = [lexical_only, both]                    # rank 1 then rank 2
    semantic = [kg.Evidence("P", 0, 10, "x" * 10, "sentence", origin="semantic")]
    merged = kg.reciprocal_rank_fusion([lexical, semantic])
    assert [ev.key for ev in merged] == [("P", 0, 10), ("P", 20, 30)]
    assert merged[0].via == "combined" and merged[1].via == "text"


def test_retrieval_without_an_index_is_the_legacy_path(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    legacy, _ = kg.retrieve(db, "FlashAttention tiling memory", 2000, semantic=False)
    assert legacy
    assert all(ev.origin != "semantic" for ev in legacy)
    no_index, _ = kg.retrieve(db, "FlashAttention tiling memory", 2000)
    assert [(ev.key, ev.source) for ev in no_index] == \
        [(ev.key, ev.source) for ev in legacy], "no index: retrieval is exactly the old one"


def test_embedding_failure_never_breaks_retrieval_or_answering(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    embed_all(db)

    def broken(model):
        raise kg.EmbeddingError("EMBED_RUNTIME_MISSING:No module named 'torch'")

    monkeypatch.setattr(kg, "embedder_for", broken)
    hits, _ = kg.retrieve(db, "FlashAttention tiling memory", 2000)
    assert hits and all(ev.origin != "semantic" for ev in hits)
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: "An answer [P:0-10].")
    result = kg.answer(db, "FlashAttention tiling memory", 2000)
    assert result["status"] == "OK"


def test_status_reports_coverage_and_pending_work(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    empty = kg.index_status(db, MODEL, pending=True)
    assert empty["model"] is None and empty["pending"] > 0
    embed_all(db)
    status = kg.index_status(db, MODEL, pending=True)
    assert status["model"] == MODEL
    assert status["sentences_indexed"] > 0
    assert status["claims"] == status["claims_indexed"] == 0
    assert status["pending"] == 0


def test_worker_embeds_the_paper_it_extracted(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    claim = {"subject": "FlashAttention", "predicate": "uses tiling", "role": "INTRODUCED",
             "evidence": "FlashAttention uses tiling to reduce memory reads and writes "
                         "between HBM and SRAM."}
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: __import__("json").dumps(
        {"claims": [claim]}))
    kg.enqueue_papers(db, ["P"])
    assert kg.index_status(db, MODEL)["sentences_indexed"] == 0
    kg.worker_step(db)
    status = kg.index_status(db, MODEL, pending=True)
    assert status["sentences_indexed"] > 0
    assert status["pending"] == 0, "the worker indexed everything it could for the paper"


def test_interface_shows_index_state_and_retrieval_source(tmp_path, monkeypatch):
    import threading
    import urllib.request

    import ui
    db, _ = build(tmp_path, monkeypatch)
    embed_all(db)
    db.close()
    monkeypatch.setattr(kg, "EMBED_FLOOR", 0.0)   # the stand-in vector is not a real cosine
    monkeypatch.setattr(kg, "_EMBEDDERS", {})
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: "Benzene boils near 80 C [P:83-154].")
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(tmp_path / "kg.sqlite3")})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Semantic index" in page and MODEL in page
        assert "1 sentences" in page or "sentences ·" in page
        assert "Index next batch" in page
        form = (b"--x\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n"
                b"boiling point of benzene\r\n--x--\r\n")
        request_ = urllib.request.Request(
            base + "/ask", data=form, method="POST", headers={
                "Content-Type": "multipart/form-data; boundary=x"})
        answer_page = urllib.request.urlopen(request_).read().decode()
        assert "via <b>semantic</b>" in answer_page or "via <b>combined</b>" in answer_page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_indexing_is_skipped_when_no_model_is_cached(tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)

    def missing(model):
        raise kg.EmbeddingError("EMBED_MODEL_NOT_CACHED:/nowhere")

    monkeypatch.setattr(kg, "embedder_for", missing)
    result = embed_all(db)
    assert result["embedded"] == 0 and "NOT_CACHED" in result["error"]
    assert rows(db) == []
    assert kg.retrieve(db, "FlashAttention", 2000)[0], "lexical retrieval still works"
