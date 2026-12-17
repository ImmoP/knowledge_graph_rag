"""KG-11 checks: configuration, column retrieval, calculations, gap loop, acquisition gate."""
import hashlib
import json

import pytest

import kg


def build(tmp_path, monkeypatch, text=None, mentions=()):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(kg, "_REGIONS", {})
    text = text or (
        "FlashAttention uses tiling to reduce memory reads between HBM and SRAM. "
        "A 4B model stores weights in lower precision when quantized. "
        "KV cache quantization stores keys and values in lower precision at long context. "
        "Long context inference with a KV cache needs memory accounting.\n"
        "\nReferences\n"
        "   Smith, J. A study of memory. Journal of Examples 12(3):1-20.\n"
    )
    (tmp_path / "P.txt").write_text(text, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", text, str(tmp_path / "P.txt"),
                 hashlib.sha256(text.encode()).hexdigest(), "TEST",
                 list(mentions), [], "2026-12-12T00:00:00+00:00")
    return db, text


def test_config_reports_ambient_override_and_the_complete_protected_boundary(tmp_path, monkeypatch):
    config = tmp_path / "kg.local.env"
    config.write_text("KG_DATA_DIR=/from/file\nKG_LLM_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setattr(kg, "CONFIG_FILE", config)
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setenv("KG_DATA_DIR", "/from/ambient")
    monkeypatch.setenv("KG_LLM_MODEL", "ambient-model")
    report = kg.config_report()
    assert any("KG_DATA_DIR" in item and "ambient" in item
               for item in report["ambient_overrides"])
    assert any("KG_LLM_MODEL" in item for item in report["ambient_overrides"])

    # An incomplete set of registries must fail closed rather than enforce a partial boundary.
    monkeypatch.setattr(kg, "PROTECTED_REGISTRIES", ("REG1.json", "REG2.json"))
    monkeypatch.setattr(kg, "_PROTECTED", [])
    (tmp_path / "REG1.json").write_text(json.dumps({"papers": [{"arxiv_id": "2305.14314"}]}),
                                       encoding="utf-8")
    ids, known = kg.protected_arxiv_ids()
    assert ids == frozenset() and not known
    assert kg.is_protected("2305.14314") and kg.is_protected("2309.06180")
    (tmp_path / "REG2.json").write_text(json.dumps({"papers": [{"arxiv_id": "2305.10601"}]}),
                                       encoding="utf-8")
    monkeypatch.setattr(kg, "_PROTECTED", [])
    ids, known = kg.protected_arxiv_ids()
    assert known and {"2305.14314", "2305.10601"} <= ids


def test_two_column_reading_view_survives_a_short_span_and_keeps_canonical_offsets():
    text = ("first column line one                    second column line one\n"
            "first column line two                    second column line two\n"
            "first column line three                  second column line three\n")
    view = kg.split_columns(text, gutter=40)
    assert "first column line one" in view and "second column line one" in view
    assert view.index("line three") < view.index("second column line one")
    assert kg.split_columns("no columns here", gutter=None) == "no columns here"


def test_semantic_targets_embed_two_column_sentences_but_keep_canonical_text_hash(tmp_path,
                                                                                 monkeypatch):
    text = ("first column left one                    second column right one\n"
            "first column left two                    second column right two\n"
            "continued left three                     continued right three.\n")
    db, stored = build(tmp_path, monkeypatch, text=text)
    seen = []

    def embed(texts):
        seen.extend(texts)
        return "test/bge", 4, [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(kg, "embedder_for", lambda model: embed)
    result = kg.index_semantic(db, model="test/bge", log=lambda m: None)
    # The long two-column sentence was skipped before; now it is embedded through its reading
    # view while offsets and the canonical content hash still point at the original span.
    assert result["embedded"] > 0
    row = db.execute("SELECT start, end, content_sha256 FROM embeddings ORDER BY start LIMIT 1"
                     ).fetchone()
    assert row and stored[row[0]:row[1]].strip()
    assert row[2] == hashlib.sha256(kg.split_columns(
        stored[row[0]:row[1]], kg.document_gutter(stored)).encode()).hexdigest()


def test_calculations_parse_4b_and_kv_cache_without_inventing_architecture():
    weight = kg.auto_calculations("run a 4B language model on 6 GB VRAM")
    sizes = {r["inputs"]["bits"]: r["result"] for r in weight}
    assert sizes == {4: 2e9, 16: 8e9}
    assert all(r["kind"] == "COMPUTED" and "not" in r["assumption"].lower()
               for r in weight)

    no_kv = kg.auto_calculations("a 4B model on 6 GB VRAM")
    assert all("kv-cache" not in r["label"] for r in no_kv)

    kv = kg.auto_calculations(
        "KV cache for 36 layers, 8 KV heads, head dim 128, context length 32768, batch size 1, "
        "16-bit")
    rows = {r["result"] for r in kv if "KV-cache" in r["label"]}
    assert rows == {2 * 32768 * 36 * 8 * 128 * 2}
    assert any("GQA" in r["label"] or "uniform KV heads" in r["label"] for r in kv)
    assert all("KV-cache" not in r["label"] or "not measured" in r["assumption"] for r in kv)

    mqa = kg.auto_calculations(
        "KV cache for 24 layers, 32 heads, 1 KV head, head dimension 128, 4096 tokens, 4-bit")
    assert any("MQA" in r["label"] for r in mqa)
    assert [r["result"] for r in kg.auto_calculations(
        "Estimate the 4-bit weight storage of a 4,000,000,000 parameter model")] == [2e9]
    assert not kg.auto_calculations("What is the boiling point of benzene?")
    # Layers are required for KV accounting: absent architecture values are not invented.
    no_layers = kg.auto_calculations(
        "KV cache for a 4B model with 32 heads, 8 KV heads, head dimension 128, 4096 tokens")
    assert not any("KV-cache" in r["label"] for r in no_layers)


def test_gaps_are_bounded_classified_and_resolved_only_by_relevant_evidence(tmp_path,
                                                                           monkeypatch):
    db, text = build(tmp_path, monkeypatch, mentions=[
        ("method", "FlashAttention", 0, 14, 0.9)])
    result = {
        "plan": {"missing": ["KV cache quantization memory", "boiling point of benzene",
                             "unrelated fifth gap about astronomy"],
                 "requirements": [], "subquestions": []},
        "synthesis": {"missing": ["FlashAttention tiling memory reads",
                                  "KV cache quantization memory", "GPU runtime benchmark"],
                      "conflicts": []},
        "limitations": [], "answer": "Not in the retrieved evidence or the graph: VRAM",
        "evidence": [],
    }
    gaps = kg.identify_gaps(db, "Explain FlashAttention in KV cache quantization.", result,
                            limit=5, semantic=False)
    assert len(gaps) <= 5
    assert all(set(g) >= {"missing_information", "related_subquestion", "why_it_matters",
                          "retrieval_query", "evidence_required", "resolution_status",
                          "category"} for g in gaps)
    categories = {g["category"] for g in gaps}
    assert "required_external_information" in categories
    external = [g for g in gaps if g["category"] == "required_external_information"]
    assert all(g["resolution_status"] == "cannot_be_evaluated" for g in external)
    # A gap closed by the graph records its evidence; an unrelated one does not.
    resolved = [g for g in gaps if g["resolution_status"] == "addressed"]
    assert resolved and all(g["evidence"] for g in resolved)


def test_solve_is_bounded_stops_on_repeated_gaps_and_never_resolves_external_by_paper(
        tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    calls = []

    def fake(messages, url=None, model=None, num_predict=None):
        calls.append(1)
        if "You plan how" in messages[0]["content"]:
            return json.dumps({
                "objective": "o", "requirements": ["memory"], "constraints": [],
                "variables": [], "subquestions": ["How does FlashAttention reduce memory?",
                                                  "What does KV cache quantization do?"],
                "missing": ["GPU runtime benchmark on this hardware"]})
        return json.dumps({"findings": [{"kind": "DIRECT",
                                         "text": "FlashAttention uses tiling [P:0-10]"}],
                           "answer": "Tiling is used [P:0-10].",
                           "missing": ["GPU runtime benchmark on this hardware"],
                           "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", fake)
    monkeypatch.setattr(kg, "discover", lambda *a, **k: [])
    monkeypatch.setattr(kg, "rank_publications", lambda topic, entries: entries)
    monkeypatch.setattr(kg, "is_protected", lambda arxiv_id: False)
    monkeypatch.setattr(kg, "protected_arxiv_ids", lambda: (frozenset(), True))
    record = kg.solve(db, "Develop a strategy for a 1B model on a small GPU.",
                      max_iterations=2, max_gaps=5, max_acquire=0, max_model_calls=6,
                      semantic=False)
    assert record["model_calls"] <= 6
    assert len(record["gaps"]) <= 5
    assert record["stop_reason"] in ("no_relevant_evidence", "same_gaps_repeated",
                                     "external_information_required", "gaps_addressed",
                                     "model_calls_budget")
    assert record["preview"] is True
    assert db.execute("SELECT count(*) FROM acquisitions").fetchone()[0] == 0


def test_gpu_model_numbers_make_a_gap_external_even_when_text_looks_like_a_missing_claim(
        tmp_path, monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    result = {
        "plan": {"missing": ["performance of 4B models on an NVIDIA RTX 3050 with 6 GB VRAM"],
                 "requirements": [], "subquestions": []},
        "synthesis": {"missing": ["quantization benchmarks for 4B models on RTX 3050"],
                      "conflicts": []},
        "limitations": [], "answer": "", "evidence": [],
    }
    gaps = kg.identify_gaps(db, "Run a 4B model on an RTX 3050.", result, limit=5, semantic=False)
    assert gaps and all(g["category"] == "required_external_information" for g in gaps)
    assert all(g["resolution_status"] == "cannot_be_evaluated" for g in gaps)


def test_retrieval_reaches_a_two_column_passage_without_hardcoding_its_terms(tmp_path,
                                                                          monkeypatch):
    text = (
        "Unrelated prose sentence about ordinary things in the first column.\n"
        "\n"
        "A left-column line about storage        a right-column line about paged blocks\n"
        "another left-column line here            another right-column line there\n"
        "a third left-column line works           a third right-column line ends.\n"
    )
    db, stored = build(tmp_path, monkeypatch, text=text)
    monkeypatch.setattr(kg, "EMBED_FLOOR", 1.1)
    ev, _ = kg.retrieve(db, "paged blocks storage", 2000, semantic=False)
    assert any(ev.paper_id == "P" and "paged blocks" in ev.body for ev in ev)
    for item in ev:
        assert stored[item.start:item.end] == item.text


def test_acquire_gap_candidates_never_overrides_protected_or_licence_gates(tmp_path,
                                                                           monkeypatch):
    db, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "is_protected", lambda arxiv_id: arxiv_id == "2305.14314")
    seen = {}
    monkeypatch.setattr(kg, "integrate_batch",
                        lambda db, ids, **kw: seen.setdefault("ids", ids) and
                        [{"arxiv_id": ids[0], "state": "failed",
                          "detail": "LICENCE_RESTRICTED"}])
    queries = [{"gap_id": 1, "candidates": [
        {"arxiv_id": "2305.14314", "selected": True},
        {"arxiv_id": "2402.99999", "selected": True}]}]
    result = kg.acquire_gap_candidates(db, queries, limit=1)
    assert result[0]["state"] == "failed" and "PROTECTED" in result[0]["detail"]
    assert seen == {}, "a protected id is never passed to acquisition"

    monkeypatch.setattr(kg, "is_protected", lambda arxiv_id: False)
    monkeypatch.setattr(kg, "integrate_batch",
                        lambda db, ids, **kw: {"results": [{"arxiv_id": ids[0],
                                                            "state": "integrated"}]})
    result = kg.acquire_gap_candidates(db, [{"gap_id": 1, "candidates": [
        {"arxiv_id": "2402.99999", "selected": True}]}], limit=1)
    assert result == [{"arxiv_id": "2402.99999", "state": "integrated"}]
