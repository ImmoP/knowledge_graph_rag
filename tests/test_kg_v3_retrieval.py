"""KG-03 checks: incremental FTS index, hybrid retrieval, citation validation, no fabrication."""
import re

import pytest

import kg

DOCS = ("R030", "X001", "X002")

# The admitted development corpus is not published with this repository.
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
    for sid in DOCS:
        kg.ingest(db, sid, "2026-12-12T00:00:00+00:00")
    return db


@requires_corpus
def test_index_is_built_per_paper_and_updates_incrementally(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    counts = lambda: {r[0]: r[1] for r in db.execute(
        "SELECT paper_id, count(*) FROM search GROUP BY paper_id")}
    assert set(counts()) == set(DOCS)
    before = counts()
    kg.ingest(db, "R030", "2026-12-12T01:00:00+00:00")     # re-ingest one paper only
    assert counts() == before                              # replaced, not duplicated
    assert all(n > 0 for n in counts().values())


@requires_corpus
def test_fts_rows_quote_the_canonical_text_they_cite(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    texts = {sid: kg.paper_text(kg.DOCS[sid]["text"]) for sid in DOCS}
    rows = db.execute("SELECT paper_id, start, end, text FROM search").fetchall()
    assert rows
    for paper, start, end, text in rows:
        assert texts[paper][start:end] == text


@requires_corpus
def test_new_paper_is_retrievable_without_a_rebuild(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    before = db.execute("SELECT count(*) FROM search").fetchone()[0]
    text = "A quokka-based calibration study. The quokka corpus was evaluated on perplexity."
    (tmp_path / "PX.txt").write_text(text, encoding="utf-8")
    kg.integrate(db, "PX", "New", text, str(tmp_path / "PX.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST",
                 [("dataset", "quokka corpus", 28, 41, 0.9),
                  ("metric", "perplexity", 65, 75, 0.9)],
                 [], "2026-12-12T00:00:00+00:00")
    assert db.execute("SELECT count(*) FROM search").fetchone()[0] > before
    rows, _ = kg.fts_match(db, ["quokka"], 10)
    assert any(r[1] == "PX" for r in rows)


@requires_corpus
def test_retrieval_respects_the_budget_and_deduplicates(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    graph, _ = kg.graph_evidence(db, "Which paper uses The Pile?", 2)
    fts = kg.fts_evidence(db, "Which paper uses The Pile?", 20)
    assert graph and fts
    kept = kg.merge_evidence(graph, fts, 1200)
    assert kept
    assert len({e.key for e in kept}) == len(kept)
    assert sum(len(e.text) + 80 for e in kept) <= 1200
    assert kg.merge_evidence(graph, fts, 10) == []


def test_citation_validation_rejects_anything_not_retrieved():
    ev = [kg.Evidence("R030", 10, 40, "x" * 30, "sentence")]
    good, bad = kg.validate_citations("fact [R030:10-40] and [R030:10-41] and [X9:1-2]", ev)
    assert good == [("R030", 10, 40)]
    assert set(bad) == {("R030", 10, 41), ("X9", 1, 2)}
    marked = kg.mark_unverified("a [R030:10-40] b [R030:10-41]", bad)
    assert "[R030:10-40]" in marked and "[UNVERIFIED CITATION]" in marked


@requires_corpus
def test_graph_edges_come_from_relations_not_cooccurrence(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    text = "The Pile is large. BERT uses attention."
    (tmp_path / "PY.txt").write_text(text, encoding="utf-8")
    kg.integrate(db, "PY", "T", text, str(tmp_path / "PY.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST",
                 [("dataset", "The Pile", 0, 8, 0.9), ("method", "BERT", 17, 21, 0.9)],
                 [], "2026-12-12T00:00:00+00:00")
    # The two mentions sit in different sentences with no cue phrase: no edge from PY.
    assert db.execute("SELECT count(*) FROM relations WHERE paper_id='PY'").fetchone()[0] == 0
    graph, _ = kg.graph_evidence(db, "The Pile and BERT", 2)
    assert not [e for e in graph if e.paper_id == "PY" and e.source == "relation"]
    ev, _ = kg.retrieve(db, "The Pile and BERT", 2000)
    assert all(any(f"-[{p}]->" in e.surface for p, _ in kg.CUES)
               for e in ev if e.source == "relation")


@requires_corpus
def test_no_evidence_is_reported_not_invented(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: pytest.fail("model must not be called"))
    result = kg.answer(db, "What is the boiling point of liquid argon?")
    assert result["status"] == "NO_EVIDENCE"
    assert result["answer"] is None


@requires_corpus
def test_answer_wires_retrieval_to_the_model_and_validates_its_citations(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    seen = {}

    def fake_chat(messages, **kw):
        prompt = messages[-1]["content"]
        seen["prompt"] = prompt
        # The model may only cite what the prompt actually contained.
        paper, start, end = re.search(r'id="([^"]+):(\d+)-(\d+)"', prompt).groups()
        seen["cited"] = (paper, int(start), int(end))
        return f"A fact [{paper}:{start}-{end}] and a fabricated one [R030:1-2]"

    monkeypatch.setattr(kg, "llm_chat", fake_chat)
    result = kg.answer(db, "Which paper uses The Pile?", 4000)
    assert result["status"] == "OK"
    assert f'id="{seen["cited"][0]}:{seen["cited"][1]}-{seen["cited"][2]}"' in seen["prompt"]
    assert result["valid_citations"] == [seen["cited"]]
    assert result["invalid_citations"] == [("R030", 1, 2)]
    assert "[UNVERIFIED CITATION]" in result["answer"]
    assert f"[{seen['cited'][0]}:{seen['cited'][1]}-{seen['cited'][2]}]" in result["answer"]
