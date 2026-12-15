"""KG-07 hotfix: a claim whose quote carries no single sentence for its subject is rejected,
and an extraction fault on one chunk cannot terminate the persistent worker.

The fixture is the production failure shape: `sentences()` splits "Eq. 3" after the
abbreviation, so `carrying` came back empty and `parse_claims` raised IndexError at
`span = carrying[0]`.
"""
import json

import kg

TEXT = (
    "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU. "
    "We start with the same RL objective as prior work, Eq. 3, under a general reward "
    "function r. "
    "The policy network represents both the language model and the (implicit) reward."
)
VALID = {"subject": "FlashAttention-2", "predicate": "reaches 225 TFLOPs/s", "value": "225",
         "unit": "TFLOPs/s", "role": "RESULT",
         "evidence": "FlashAttention-2 reaches training speed of up to 225 TFLOPs/s "
                     "per A100 GPU."}
SPLIT_SUBJECT = {"subject": "Eq. 3", "predicate": "defines the general reward function",
                 "role": "DEPENDENCY",
                 "evidence": "We start with the same RL objective as prior work, Eq. 3, "
                             "under a general reward function r."}


def response(*claims):
    return json.dumps({"claims": list(claims)})


def build(tmp_path, monkeypatch, chunks=None):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention-2", 0, 16, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    if chunks:
        monkeypatch.setattr(kg, "chunks", lambda text: chunks)
    return db


def test_a_quote_with_no_sentence_carrying_its_subject_is_rejected_not_crashing(tmp_path,
                                                                              monkeypatch):
    db = build(tmp_path, monkeypatch)
    accepted, rejected = kg.parse_claims(db, "P", response(SPLIT_SUBJECT), TEXT, 0, "test-model")
    assert accepted == []
    assert [r for r, _ in rejected] == ["EVIDENCE_NOT_ONE_SENTENCE"], rejected


def test_a_malformed_claim_does_not_discard_its_valid_sibling(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    accepted, rejected = kg.parse_claims(db, "P", response(SPLIT_SUBJECT, VALID), TEXT, 0,
                                         "test-model")
    assert [c["subject"] for c in accepted] == ["FlashAttention-2"]
    assert [r for r, _ in rejected] == ["EVIDENCE_NOT_ONE_SENTENCE"]
    (claim,) = accepted
    assert TEXT[claim["start"]:claim["end"]] == claim["text"]


def test_unsupported_evidence_is_rejected_with_its_reason_and_never_stored(tmp_path,
                                                                          monkeypatch):
    db = build(tmp_path, monkeypatch)
    raw = response(SPLIT_SUBJECT, VALID, {"subject": "FlashAttention-2", "predicate": "x",
                                         "role": "RESULT",
                                         "evidence": "FlashAttention-2 is 40x faster."})
    accepted, rejected = kg.parse_claims(db, "P", raw, TEXT, 0, "test-model")
    assert len(accepted) == 1 and len(rejected) == 2
    assert [r for r, _ in rejected] == ["EVIDENCE_NOT_ONE_SENTENCE", "EVIDENCE_NOT_VERBATIM"]
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 0, \
        "rejections are not stored as claims"


def test_rejection_accounting_counts_both_sides_of_a_mixed_chunk(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: response(SPLIT_SUBJECT, VALID))
    assert kg.worker_step(db)["status"] == "PROGRESS"
    claims, rejected = db.execute(
        "SELECT claims, rejected FROM claim_runs WHERE paper_id='P'").fetchone()
    assert (claims, rejected) == (1, 1)


def test_an_internal_extraction_fault_is_bounded_and_keeps_finished_chunks(tmp_path,
                                                                         monkeypatch):
    db = build(tmp_path, monkeypatch, chunks=[(0, 76), (76, len(TEXT))])
    kg.enqueue_papers(db, ["P"])
    real, boom, logs = kg.parse_claims, [], []

    def crashing(*a, **k):
        if not boom:
            boom.append(1)
            raise IndexError("list index out of range")
        return real(*a, **k)

    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: response(VALID))
    assert kg.worker_step(db)["status"] == "PROGRESS"          # chunk 0 stored
    monkeypatch.setattr(kg, "parse_claims", crashing)

    result = kg.worker_step(db, log=logs.append)               # chunk 1 faults in the parser
    assert result["status"] == "RETRY" and "INTERNAL_ERROR:IndexError" in result["detail"]
    assert logs and "IndexError" in logs[0] and "Traceback" in logs[0], logs
    queued, done, detail = db.execute(
        "SELECT status, done, detail FROM claim_runs WHERE paper_id='P'").fetchone()
    assert queued == "PENDING" and done == "0", "the faulted chunk is not marked done"
    assert detail.startswith("INTERNAL_ERROR:IndexError"), detail
    assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 1, \
        "the claim from chunk 0 is preserved"

    with db:      # skip the backoff the retry policy sets
        db.execute("UPDATE claim_runs SET next_attempt_at=NULL WHERE paper_id='P'")
    assert kg.worker_step(db)["status"] == "COMPLETE"
    assert db.execute("SELECT status, done FROM claim_runs WHERE paper_id='P'").fetchone() \
        == ("COMPLETE", "0,1")


def test_a_persistent_internal_fault_ends_failed_not_in_an_infinite_retry(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    kg.enqueue_papers(db, ["P"])

    def boom(*a, **k):
        raise IndexError("list index out of range")

    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: response(VALID))
    monkeypatch.setattr(kg, "parse_claims", boom)
    for attempt in range(1, kg.MAX_ATTEMPTS + 1):
        result = kg.worker_step(db, log=lambda m: None)
        assert result["status"] == ("FAILED" if attempt == kg.MAX_ATTEMPTS else "RETRY")
        with db:
            db.execute("UPDATE claim_runs SET next_attempt_at=NULL WHERE paper_id='P'")
    assert kg.worker_step(db) is None
    assert db.execute("SELECT status FROM claim_runs WHERE paper_id='P'").fetchone()[0] \
        == "FAILED"
