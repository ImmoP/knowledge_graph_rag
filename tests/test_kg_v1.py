"""KG-01 checks: idempotent ingestion, evidence integrity, and no co-occurrence-only edges."""
import pytest

import kg

DOCS = ("R030", "X001", "X002")

# The admitted development corpus is not published with this repository.
requires_corpus = pytest.mark.skipif(not kg.corpus_available(), reason=kg.CORPUS_REQUIRED)


def build(tmp_path):
    db = kg.connect(tmp_path / "kg.sqlite3")
    for sid in DOCS:
        kg.ingest(db, sid, "2026-12-12T00:00:00+00:00")
    return db


def counts(db):
    return tuple(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                 for t in ("papers", "entities", "mentions", "relations"))


@requires_corpus
def test_reingest_is_idempotent(tmp_path):
    db = build(tmp_path)
    before = counts(db)
    for sid in DOCS:
        kg.ingest(db, sid, "2026-12-12T01:00:00+00:00")
    assert counts(db) == before


@requires_corpus
def test_every_mention_offset_is_verbatim(tmp_path):
    db = build(tmp_path)
    texts = {sid: kg.data_file(doc["text"]).read_text(encoding="utf-8")
             for sid, doc in kg.DOCS.items()}
    rows = db.execute("SELECT paper_id, surface, start, end FROM mentions").fetchall()
    assert rows
    for paper, surface, start, end in rows:
        assert texts[paper][start:end] == surface, (paper, start, end)


@requires_corpus
def test_every_relation_is_cued_between_its_two_mentions(tmp_path):
    db = build(tmp_path)
    texts = {sid: kg.data_file(doc["text"]).read_text(encoding="utf-8")
             for sid, doc in kg.DOCS.items()}
    cue = dict(kg.CUES)
    rows = db.execute(
        "SELECT r.paper_id, r.predicate, r.evidence_start, r.evidence_end, r.evidence_text,"
        " sm.start, sm.end, om.start, om.end FROM relations r"
        " JOIN mentions sm ON sm.mention_id=r.subject_mention_id"
        " JOIN mentions om ON om.mention_id=r.object_mention_id").fetchall()
    assert rows
    for paper, predicate, start, end, text, s_start, s_end, o_start, o_end in rows:
        assert texts[paper][start:end] == text
        assert s_start < s_end <= o_start < o_end     # subject before object, same order
        gap = texts[paper][s_end:o_start]
        assert cue[predicate].search(gap), (paper, predicate, gap)


@requires_corpus
def test_one_surface_two_types_stays_two_entities(tmp_path):
    """Conservative resolution: same surface under two types is never merged into one entity."""
    db = build(tmp_path)
    for norm, kinds in db.execute(
            "SELECT norm_surface, count(DISTINCT type) FROM entities"
            " GROUP BY norm_surface").fetchall():
        ids = db.execute("SELECT entity_id FROM entities WHERE norm_surface=?",
                         (norm,)).fetchall()
        assert len(ids) == kinds
    assert db.execute("SELECT count(*) FROM entities WHERE norm_surface=''").fetchone()[0] == 0


def test_ner_parenthetical_name_survives_normalisation():
    assert kg.norm_surface("GPT-NeoX (20B)") == "gpt-neox (20b)"
    assert kg.norm_surface("The  Pile.") == "the pile"
    # no over-folding: different names stay different
    assert kg.norm_surface("GPT-2") != kg.norm_surface("GPT-3")


@requires_corpus
def test_cross_paper_entities_exist(tmp_path):
    db = build(tmp_path)
    shared = db.execute(
        "SELECT count(*) FROM (SELECT entity_id FROM mentions"
        " GROUP BY entity_id HAVING count(DISTINCT paper_id) > 1)").fetchone()[0]
    assert shared > 0


@requires_corpus
def test_stats_match_tables(tmp_path):
    db = build(tmp_path)
    s = kg.stats(db)
    assert (s["papers"], s["entities"], s["mentions"], s["relations"]) == counts(db)
