"""KG-06 checks: claim schema, evidence-bound extraction, relation verdicts, answer checks.

The local model is a stand-in speaking the same contract the real endpoint does; the graph is a
temp copy built from the frozen baseline papers, never the production file.
"""
import json

import pytest

import kg
import ui

TEXT = (
    "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU. "
    "We compare against a standard attention implementation. "
    "While FlashAttention is already 2-4x faster than a standard attention implementation, "
    "its backward pass is even more challenging. "
    "The method depends on shared memory size."
)


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention-2", 0, 16, 0.9),
                  ("method", "FlashAttention", 205, 220, 0.9),
                  ("metric", "training speed", 24, 38, 0.9)],
                 [], "2026-12-12T00:00:00+00:00")
    return db


def response(*claims):
    return json.dumps({"claims": list(claims)})


def test_claim_offsets_are_the_verbatim_sentence_and_quotes_survive_layout(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    chunk = TEXT
    accepted, rejected = kg.parse_claims(
        db, "P", response({"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s",
                           "value": "225", "unit": "TFLOPs/s", "role": "RESULT",
                           "evidence": "FlashAttention-2 reaches training speed of up to "
                                       "225 TFLOPs/s per A100 GPU."}),
        chunk, 0, "test-model")
    assert rejected == []
    (claim,) = accepted
    assert TEXT[claim["start"]:claim["end"]] == claim["text"]
    assert claim["subject_entity_id"] == kg.resolve_claim_entity(db, "FlashAttention-2")
    kg.store_claims(db, "P", [dict(claim, chunk=0)], "2026-12-12T00:00:00+00:00")
    kg.store_claims(db, "P", [dict(claim, chunk=0)], "2026-12-12T00:00:00+00:00")
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 1


def test_unsupported_or_malformed_claims_are_rejected_not_stored(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    cases = [
        ("not json at all", "MALFORMED_JSON"),
        (response({"predicate": "x", "role": "RESULT", "evidence": "We compare against a "
                                                                  "standard attention implementation."}),
         "MISSING_SUBJECT_OR_PREDICATE"),
        (response({"subject": "FlashAttention-2", "predicate": "x", "role": "GUESS",
                   "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s "
                               "per A100 GPU."}), "UNKNOWN_ROLE"),
        (response({"subject": "FlashAttention-2", "predicate": "x", "role": "RESULT",
                   "evidence": "FlashAttention-2 is 40x faster on an H100."}),
         "EVIDENCE_NOT_VERBATIM"),
        # A real sentence, but the number is not in it: the model moved a number.
        (response({"subject": "FlashAttention", "predicate": "x", "role": "RESULT",
                   "value": "10-20", "evidence": "While FlashAttention is already 2-4x faster "
                           "than a standard attention implementation, its backward pass is even "
                           "more challenging."}), "VALUE_NOT_IN_EVIDENCE"),
        # The subject is not the one the sentence is about.
        (response({"subject": "FlashAttention-2", "predicate": "x", "role": "COMPARISON",
                   "baseline": "a standard attention implementation",
                   "evidence": "While FlashAttention is already 2-4x faster than a standard "
                               "attention implementation, its backward pass is even more "
                               "challenging."}), "SUBJECT_NOT_IN_EVIDENCE"),
        (response({"subject": "FlashAttention-2", "predicate": "x", "role": "RESULT",
                   "unit": "of the theoretical maximum FLOPs/s per device",
                   "value": "225", "evidence": "FlashAttention-2 reaches training speed of up "
                   "to 225 TFLOPs/s per A100 GPU."}), "UNIT_NOT_A_UNIT"),
        (response({"subject": "FlashAttention-2", "predicate": "x", "role": "RESULT",
                   "value": "very fast", "evidence": "FlashAttention-2 reaches training speed "
                   "of up to 225 TFLOPs/s per A100 GPU."}), "VALUE_NOT_NUMERIC"),
    ]
    for raw, expected in cases:
        accepted, rejected = kg.parse_claims(db, "P", raw, TEXT, 0, "test-model")
        assert accepted == [], raw
        assert expected in [r[0] for r in rejected], (expected, rejected)


def test_prefix_duplicate_of_one_statement_is_kept_once(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    evidence = "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU."
    accepted, _ = kg.parse_claims(db, "P", response(
        {"subject": "FlashAttention-2", "predicate": "reaches training speed of up to",
         "value": "225", "unit": "TFLOPs/s", "role": "RESULT", "evidence": evidence},
        {"subject": "FlashAttention-2",
         "predicate": "reaches training speed of up to 225 TFLOPs/s per A100 GPU",
         "value": "225", "unit": "TFLOPs/s", "role": "RESULT", "evidence": evidence},
    ), TEXT, 0, "test-model")
    assert len(accepted) == 1
    assert accepted[0]["predicate"].endswith("A100 GPU")


def test_extraction_is_resumable_and_a_failure_keeps_the_paper(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    calls = []

    def fake_chat(messages, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise kg.ExtractionError("LLM_UNAVAILABLE:test")
        return response({"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s",
                         "value": "225", "unit": "TFLOPs/s", "role": "RESULT",
                         "evidence": "FlashAttention-2 reaches training speed of up to "
                                     "225 TFLOPs/s per A100 GPU."})

    monkeypatch.setattr(kg, "llm_chat", fake_chat)
    monkeypatch.setattr(kg, "chunks", lambda text: [(0, len(text) // 2), (len(text) // 2, len(text))])
    with pytest.raises(kg.ExtractionError):
        kg.extract_claims(db, "P")
    assert db.execute("SELECT count(*) FROM papers WHERE paper_id='P'").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM mentions WHERE paper_id='P'").fetchone()[0] == 3
    run = db.execute("SELECT status, detail FROM claim_runs WHERE paper_id='P'").fetchone()
    assert run[0] == "FAILED" and "LLM_UNAVAILABLE" in run[1]

    # The failed run finished chunk 0 only, so the next call resumes at chunk 1 and is done.
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: response(
        {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU."}))
    result = kg.extract_claims(db, "P")
    assert result["processed"] == 1, "the failed run's finished chunk is not asked again"
    assert result["status"] == "COMPLETE"
    assert kg.extract_claims(db, "P")["status"] == "ALREADY_COMPLETE"   # no second full run
    assert db.execute("SELECT count(*) FROM papers").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 1, (
        "a re-run of the same chunk writes no duplicate")


def test_measure_cannot_use_a_method_but_the_relation_is_kept(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    text = ("We measure demographic representation using total variation distance. "
            "The model uses total variation distance for the reward.")
    (tmp_path / "Q.txt").write_text(text, encoding="utf-8")
    at = lambda s, frm=0: ((i := text.index(s, frm)), i + len(s))
    mentions = [("metric", "demographic representation", *at("demographic representation"), 0.9),
                ("metric", "total variation distance", *at("total variation distance"), 0.9),
                ("method", "The model", *at("The model"), 0.9),
                ("metric", "total variation distance", *at("total variation distance", 80), 0.9)]
    relations = kg.extract_relations(text, mentions)
    assert relations, "the cue is present, so the edge is extracted and then judged"
    kg.integrate(db, "Q", "T", text, str(tmp_path / "Q.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST", mentions, relations,
                 "2026-12-12T00:00:00+00:00")
    verdicts = {(r[2], r[0], r[1]) for r in db.execute(
        "SELECT r.validation, r.validation_detail, (SELECT surface FROM mentions WHERE"
        " mention_id=r.subject_mention_id) FROM relations r WHERE r.paper_id='Q'")}
    assert ("demographic representation", "FLAGGED",
            "SUBJECT_TYPE_METRIC_CANNOT_USE") in verdicts
    assert ("The model", "SUPPORTED", "ACTOR_USES_METRIC") in verdicts
    # Flagged rows stay in the graph, keep their evidence, and never become retrieval evidence.
    assert db.execute("SELECT count(*) FROM relations WHERE paper_id='Q'").fetchone()[0] >= 2
    db.execute("UPDATE relations SET validation=NULL")
    kg.backfill_validation(db)
    graph, _ = kg.graph_evidence(db, "demographic representation", 2)
    assert not [e for e in graph if e.source == "relation"
                and (e.surface or "").startswith("demographic representation")]


def passage(text, start=0, claim=None):
    return kg.Evidence("P", start, start + len(text), text, "claim" if claim else "sentence",
                       claim=claim and {"subject": claim})


def test_answer_marks_a_number_the_cited_passage_does_not_state():
    evidence = [passage("while FlashAttention is already 2-4x faster than a standard attention "
                        "implementation", 0, "FlashAttention")]
    answer = ("ANSWER: FlashAttention-2 achieves the 2-4x speedup [P:0-84]. "
              "MISSING EVIDENCE: memory savings for FlashAttention-2.")
    valid, invalid, checked, findings = kg.validate_answer(answer, evidence)
    assert invalid == []
    assert checked == 1
    checks = {i["check"] for i in findings[0]["issues"]}
    assert "SUBJECT_ABSENT_FROM_EVIDENCE" in checks, findings
    marked = kg.mark_unsupported(kg.mark_unverified(answer, invalid), findings)
    assert "[UNSUPPORTED: subject absent from evidence]" in marked
    assert "MISSING EVIDENCE" in marked


def test_a_true_sentence_of_the_passage_passes_the_checks():
    evidence = [passage("FlashAttention is already 2-4x faster than a standard attention "
                        "implementation", 0, "FlashAttention")]
    answer = "FlashAttention is 2-4x faster than a standard attention implementation [P:0-78]."
    *_, findings = kg.validate_answer(answer, evidence)
    assert findings[0]["issues"] == []


def test_model_names_and_citations_are_not_read_as_numbers():
    ev = [passage("FlashAttention-2 reaches 225 TFLOPs/s per A100 GPU", 0, "FlashAttention-2")]
    answer = ("FlashAttention-2 reaches 225 TFLOPs/s per A100 GPU [P:0-50], as in "
              "[ARXIV:2205.14135].")
    *_, findings = kg.validate_answer(answer, ev)
    assert findings[0]["issues"] == [], findings
    # A number the passage does not state is still caught.
    *_, findings = kg.validate_answer("FlashAttention-2 reaches 400 TFLOPs/s [P:0-50].", ev)
    assert findings[0]["issues"][0]["check"] == "NUMBER_ABSENT_FROM_EVIDENCE"


def test_claims_are_retrieved_with_their_subject_not_their_paper(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    accepted, _ = kg.parse_claims(db, "P", response(
        {"subject": "FlashAttention", "predicate": "is 2-4x faster than standard attention",
         "value": "2-4x", "baseline": "a standard attention implementation",
         "role": "COMPARISON",
         "evidence": "While FlashAttention is already 2-4x faster than a standard attention "
                     "implementation, its backward pass is even more challenging."},
        {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per "
                     "A100 GPU."}), TEXT, 0, "test-model")
    for c in accepted:
        c["chunk"] = 0
    kg.store_claims(db, "P", accepted, "2026-12-12T00:00:00+00:00")
    second = kg.claim_evidence(db, "What speedup did FlashAttention-2 reach?", [
        (eid, norm, typ) for eid, norm, typ in db.execute(
            "SELECT entity_id, norm_surface, type FROM entities") if norm == "flashattention-2"])
    assert second and all("FlashAttention-2" in e.text for e in second)
    both = kg.claim_evidence(db, "Compare FlashAttention and FlashAttention-2", [])
    assert {e.claim["subject"] for e in both} == {"FlashAttention", "FlashAttention-2"}
    evidence, seeds = kg.retrieve(db, "What speedup did FlashAttention-2 reach?", 4000)
    assert any(e.source == "claim" for e in evidence)


def test_a_question_for_limitations_finds_the_limitation_claims(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    text = ("FlashAttention is fast. Its backward pass keeps more values in SRAM than the "
            "forward pass. The implementation is left to future work on newer hardware.")
    (tmp_path / "R.txt").write_text(text, encoding="utf-8")
    kg.integrate(db, "R", "T", text, str(tmp_path / "R.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention", 0, 14, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    at = lambda s: text.index(s)
    kg.store_claims(db, "R", [
        {"claim_id": "c1", "chunk": 0, "subject": "FlashAttention",
         "subject_entity_id": kg.resolve_claim_entity(db, "FlashAttention"),
         "predicate": "is fast", "object": None, "object_entity_id": None, "result": None,
         "baseline": None, "value": None, "unit": None, "conditions": None,
         "limitation": None, "role": "RESULT", "start": at("FlashAttention is fast"),
         "end": at("FlashAttention is fast") + 21, "text": "FlashAttention is fast",
         "model": "m"},
        {"claim_id": "c2", "chunk": 0, "subject": "backward pass",
         "subject_entity_id": None, "predicate": "keeps more values in SRAM",
         "object": None, "object_entity_id": None, "result": None, "baseline": None,
         "value": None, "unit": None, "conditions": None,
         "limitation": "more values to keep in SRAM than the forward pass",
         "role": "LIMITATION", "start": at("Its backward pass"),
         "end": text.index("forward pass.") + 13, "text": text[at("Its backward pass"):
         text.index("forward pass.") + 13], "model": "m"},
    ], "2026-12-12T00:00:00+00:00")
    assert kg.asked_roles("What limitations are identified?") == ["LIMITATION"]
    rows = kg.claim_rows(db, "What limitations are identified in FlashAttention?", [
        (eid, norm, typ) for eid, norm, typ in db.execute(
            "SELECT entity_id, norm_surface, type FROM entities") if norm == "flashattention"])
    assert rows[0]["role"] == "LIMITATION", rows         # the asked-for role leads
    assert any(r["subject"] == "backward pass" for r in rows), \
        "a limitation of the paper's own method is retrieved even when its subject is not the seed"
    assert not kg.asked_roles("How fast is FlashAttention?")


def test_bibliography_entries_are_not_offered_as_evidence(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    text = ("Attention is quadratic. Complexity analysis is in Section 3.\n\nReferences\n"
            "Integral Equations and Operator Theory 34(3):293-324, 1999.\n")
    (tmp_path / "B.txt").write_text(text, encoding="utf-8")
    kg.integrate(db, "B", "T", text, str(tmp_path / "B.txt"),
                 kg.hashlib.sha256(text.encode()).hexdigest(), "TEST", [], [],
                 "2026-12-12T00:00:00+00:00")
    assert text[kg.body_span(text)[1]:].lstrip("\n").startswith("References")
    hits = kg.fts_evidence(db, "Integral Equations Operator Theory complexity", 10)
    assert not [h for h in hits if "Integral Equations" in h.text]


def test_claim_cards_show_evidence_status_and_model(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    accepted, _ = kg.parse_claims(db, "P", response(
        {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT", "conditions": "A100 GPU",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per "
                     "A100 GPU."}), TEXT, 0, "test-model")
    for c in accepted:
        c["chunk"] = 0
    kg.store_claims(db, "P", accepted, "2026-12-12T00:00:00+00:00")
    page = "".join(ui.claim_cards(db, paper_id="P"))
    assert "UNVERIFIED_EXTRACTED" in page and "test-model" in page
    assert "225" in page and "A100 GPU" in page and "FlashAttention-2" in page
    assert "not a confirmed scientific fact" in page
