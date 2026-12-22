"""KG-09 checks: bounded decomposition, reserved evidence, evidence quality, arithmetic, verification.

The local model is a stand-in speaking the same JSON contract the pipeline asks the real
endpoint for; the graph is a temp copy built from the frozen baseline papers, never production.
"""
import json
import re

import pytest

import kg
import ui

TEXT = (
    "FlashAttention uses tiling and recomputation to reduce memory reads and writes between "
    "HBM and SRAM while computing exact attention. "
    "FlashAttention-2 improves work partitioning between warps on the GPU. "
    "Direct preference optimization optimizes a classification loss on preference pairs. "
    "The theoretical weight storage of a model is its parameter count times its precision.\n"
    "\n"
    "References\n"
    "   Smith, J. A study of memory. Journal of Examples 12(3):1-20.\n"
    "\n"
    "A    Additional Derivations\n"
    "The appendix derives the tiling bound from the block sizes. "
    "The appendix shows that the recomputation pass has a lower memory peak.\n"
)

MODEL = "test/model"


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(kg, "_REGIONS", {})
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention", 0, 14, 0.9),
                  ("method", "FlashAttention-2", 147, 163, 0.9),
                  ("method", "Direct preference optimization", 202, 233, 0.9)],
                 [], "2026-12-12T00:00:00+00:00")
    return db


def chat(replies):
    """A local-model stand-in: each call returns the next scripted reply."""
    calls = []

    def fake(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None):
        calls.append(messages)
        return json.dumps(replies[len(calls) - 1])
    return fake, calls


# ---------------------------------------------------------------- decomposition

def test_plan_is_bounded_validated_and_falls_back_without_the_model(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    question = "Compare FlashAttention and DPO for memory-efficient training."
    plan, errors = kg.plan_validate(json.dumps({
        "objective": "Compare two methods.",
        "requirements": ["memory", "objective"],
        "constraints": [],
        "variables": [],
        "subquestions": [f"Subquestion number {i} about the methods" for i in range(9)],
        "missing": ["no GPU measurements"]}), kg.REASON_SUBQUESTIONS)
    assert errors == ["PLAN_TRIMMED_SUBQUESTIONS"]
    assert len(plan["subquestions"]) == kg.REASON_SUBQUESTIONS          # the bound holds
    assert kg.plan_validate("not json", 4) == (None, ["PLAN_NOT_JSON"])

    good, errors = kg.plan_validate(json.dumps({
        "objective": "Compare two methods.", "requirements": ["memory"],
        "constraints": [], "variables": [], "missing": [],
        "subquestions": ["How does FlashAttention reduce memory traffic?",
                         "What objective does DPO optimise?"]}), kg.REASON_SUBQUESTIONS)
    assert not errors and len(good["subquestions"]) == 2

    fallback, calls, errors = kg.plan_question(
        db, question, 4, url="http://127.0.0.1:9/api/chat")
    assert calls == 1 and fallback["source"] == "fallback"
    assert 1 <= len(fallback["subquestions"]) <= kg.REASON_SUBQUESTIONS
    assert errors and errors[0].startswith("PLAN_LLM_UNAVAILABLE")


def test_simple_factual_question_keeps_the_fast_path(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    assert not kg.complex_question(db, "What is the boiling point of benzene?")
    assert kg.complex_question(db, "Explain how FlashAttention reduces memory bottlenecks "
                                   "while preserving exact attention.")


# ---------------------------------------------------------------- retrieval + quality

def test_each_subquestion_reserves_its_share_and_appendix_is_labelled(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    plan = {"objective": "tiling", "requirements": [], "constraints": [], "variables": [],
            "subquestions": ["How does tiling reduce memory?",
                             "What does preference optimization optimize?"],
            "missing": [], "source": "model"}
    evidence, trace, refinements = kg.reason_evidence(db, plan, budget=1200)
    assert trace and all(t["evidence"] for t in trace)
    assert refinements <= kg.REASON_REFINEMENTS
    keys = [ev.key for ev in evidence]
    assert len(keys) == len(set(keys))                 # no span paid for twice
    assert len({ev.paper_id for ev in evidence}) == 1
    assert sum(len(ev.text) + 80 for ev in evidence) <= 1200 + kg.REASON_APPENDIX + 300

    body_end, appendix, _ = kg.reason_regions(db, "P")
    assert kg.body_span(TEXT)[1] == body_end            # production boundary unchanged
    assert appendix is not None                         # the appendix after References is found
    assert kg.region_of(db, "P", body_end + 40, body_end + 60) == "references"


def test_claim_fields_are_kept_only_where_the_quoted_sentence_states_them(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    start = TEXT.index("The theoretical weight storage")
    sentence = TEXT[start:TEXT.index(".", start) + 1]
    ev = kg.Evidence("P", start, start + len(sentence), sentence, "claim",
                     claim={"claim_id": "c1", "subject": "weight storage", "role": "RESULT",
                            "object": None, "result": None, "baseline": None,
                            "value": "312", "unit": "TFLOPs/s", "conditions": "A100",
                            "limitation": None})
    claim, issues = kg.sanitize_claim(ev)
    assert {i["check"] for i in issues} == {"CLAIM_VALUE_ABSENT", "CLAIM_FIELD_ABSENT"}
    assert claim["value"] is None and claim["unit"] is None and claim["conditions"] is None
    assert claim["subject"] == "weight storage"
    assert "fields_verified" in claim


def test_quality_check_drops_bibliography_spans_and_offset_mismatches(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    good = kg.Evidence("P", 0, 40, TEXT[:40], "sentence")
    pasted = kg.Evidence("P", 0, 40, TEXT[5:45], "sentence")
    ref = TEXT.index("Smith, J.")
    bibliography = kg.Evidence("P", ref, ref + 20, TEXT[ref:ref + 20], "sentence")
    kept, claims, issues = kg.quality_check(db, [good, pasted, bibliography])
    assert kept == [good] and not claims
    assert issues[pasted.key][0]["check"] == "OFFSET_MISMATCH"
    assert issues[bibliography.key][0]["check"] == "BIBLIOGRAPHY_SPAN"


# ---------------------------------------------------------------- arithmetic

def test_safe_eval_allows_arithmetic_and_refuses_execution():
    assert kg.safe_eval("parameters * bits / 8", {"parameters": 4e9, "bits": 4}) == 2e9
    assert kg.safe_eval("2 * (3 + 1)") == 8
    for expression in ("__import__('os').system('true')", "open('x')", "a.b",
                       "1 / 0", "9 ** 99", "x" * 0):
        with pytest.raises((ValueError, SyntaxError)):
            kg.safe_eval(expression, {"x": 1})


def test_weight_storage_is_computed_from_the_question_and_nothing_hardcoded():
    rows = kg.auto_calculations("the weight storage of a four-billion-parameter model at "
                                "4-bit and 16-bit precision")
    sizes = {row["inputs"]["bits"]: row["result"] for row in rows}
    assert sizes == {4: 2e9, 16: 8e9}
    assert all(row["kind"] == "COMPUTED" and "GiB" in row["detail"] for row in rows)
    assert kg.auto_calculations("What is the boiling point of benzene?") == []


# ---------------------------------------------------------------- verification

def test_derived_finding_needs_two_premises_and_numbers_need_a_source(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    (tmp_path / "Q.txt").write_text(TEXT, encoding="utf-8")
    kg.integrate(db, "Q", "Paper", TEXT, str(tmp_path / "Q.txt"),
                 kg.hashlib.sha256(TEXT.encode()).hexdigest(), "TEST", [],
                 [], "2026-12-12T00:00:00+00:00")
    a = kg.Evidence("P", 0, 122, TEXT[:122], "sentence")
    b = kg.Evidence("Q", 124, 200, TEXT[124:200], "sentence")
    evidence = [a, b]
    calc = [{"kind": "COMPUTED", "source": "question", "label": "storage",
             "inputs": {"parameters": 4e9}, "expression": "parameters * 4 / 8",
             "result": 2e9, "unit": "bytes", "detail": f"{2e9:.6g} bytes",
             "assumption": "weights only"}]
    data = {"findings": [
        {"kind": "DIRECT", "text": f"Tiling cuts memory traffic {a.cite()}"},
        {"kind": "DERIVED", "text": f"Tiling is combined with warp partitioning {a.cite()}"
                                    f" {b.cite()}"},
        {"kind": "DERIVED", "text": f"One paper only {a.cite()}"},
        {"kind": "DIRECT", "text": f"FlashAttention is 99% faster {a.cite()}"},
        {"kind": "DIRECT", "text": "Invented claim about GPTQ [X:1-2]"}],
        "answer": f"Tiling cuts memory traffic {a.cite()}."}
    verification = kg.verify_reasoning(db, data, evidence, {}, calc, {}, data["answer"])
    by_text = {f["text"]: f for f in verification["findings"]}
    assert by_text[f"Tiling cuts memory traffic {a.cite()}"]["issues"] == []
    assert by_text[f"Tiling is combined with warp partitioning {a.cite()} {b.cite()}"][
        "issues"] == []
    derived = [f for f in verification["findings"] if "One paper only" in f["text"]][0]
    assert "SINGLE_PAPER_INFERENCE" in {i["check"] for i in derived["issues"]}
    numbers = [f for f in verification["findings"] if "99%" in f["text"]][0]
    assert "NUMBER_WITHOUT_SOURCE" in {i["check"] for i in numbers["issues"]}
    invented = [f for f in verification["findings"] if "GPTQ" in f["text"]][0]
    assert invented["kind"] == "ASSUMPTION"              # no valid citation: not a finding
    assert "TERM_NOT_IN_EVIDENCE" in {i["check"] for i in invented["issues"]}
    assert verification["counts"]["multi_paper_findings"] == 1


# ---------------------------------------------------------------- end to end

def test_reason_runs_two_bounded_calls_and_reports_a_cross_paper_conclusion(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    other = ("Preference optimization optimizes a preference loss over pairs of responses. "
             "It requires paired preference data collected from annotators.\n")
    (tmp_path / "Q.txt").write_text(other, encoding="utf-8")
    kg.integrate(db, "Q", "Second", other, str(tmp_path / "Q.txt"),
                 kg.hashlib.sha256(other.encode()).hexdigest(), "TEST",
                 [("method", "Preference optimization", 0, 22, 0.9)],
                 [], "2026-12-12T00:00:00+00:00")

    seen = {}

    def fake(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None):
        user = messages[-1]["content"]
        if "You plan how to answer" in messages[0]["content"]:
            return json.dumps({
                "objective": "Combine two methods.", "requirements": ["memory"],
                "constraints": [], "variables": [], "missing": ["no GPU measurement"],
                "subquestions": ["How does FlashAttention reduce memory traffic?",
                                 "What objective does preference optimization optimise?"]})
        ids = re.findall(r'id="([^"]+)"', user)
        by_paper = {}
        for label in ids:
            by_paper.setdefault(label.split(":")[0], label)
        picks = list(by_paper.values())
        a = picks[0]
        b = picks[1] if len(picks) > 1 else picks[0]
        seen["papers"] = {a.split(":")[0], b.split(":")[0]}
        return json.dumps({
            "findings": [
                {"kind": "DIRECT", "text": f"Tiling cuts HBM traffic [{a}]"},
                {"kind": "DERIVED", "text": f"Memory traffic and preference loss are "
                                            f"separate bottlenecks [{a}] [{b}]"}],
            "answer": f"Tiling cuts HBM traffic [{a}]. This implies the two address separate "
                      f"bottlenecks [{a}] [{b}].",
            "missing": [], "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", fake)
    result = kg.reason(db, "Can FlashAttention and preference optimization be combined in a "
                           "training pipeline? Explain which components address different "
                           "problems.", url="unused")
    assert result["model_calls"] == 2                    # plan and synthesis, nothing more
    assert result["plan"]["source"] == "model"
    assert len(result["plan"]["subquestions"]) <= kg.REASON_SUBQUESTIONS
    assert len({ev.paper_id for ev in result["evidence"]}) == 2
    assert result["verification"]["counts"]["multi_paper_findings"] == 1
    assert "Direct evidence" in result["answer"] and "Derived inference" in result["answer"]
    assert "Missing evidence" in result["answer"]          # the plan's gap survives
    assert "Corpus coverage" in result["answer"]           # methods are scoped to the corpus
    assert "flashattention" in result["answer"].casefold()
    assert result["latency_s"] >= 0 and result["evidence"]
    page = ui.reason_html(db, result, result["question"])
    assert "Final answer" in page and "Findings and verification" in page
    assert "Calculations" not in page                     # no arithmetic was needed


def test_user_supplied_gpu_identifier_is_not_an_unsupported_number(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    passage = kg.Evidence("P", 0, 67, TEXT[:67], "sentence")
    question = "Run a 4B model on an NVIDIA RTX 3050 with 6 GB VRAM."
    finding = (f"FlashAttention uses tiling to reduce memory reads on RTX 3050 "
               f"{passage.cite()}.")
    verification = kg.verify_reasoning(
        db, {"findings": [{"kind": "DIRECT", "text": finding}],
             "answer": f"FlashAttention reduces memory reads on an RTX 3050 {passage.cite()}."},
        [passage], {}, [], {}, f"FlashAttention reduces memory reads on an RTX 3050 "
        f"{passage.cite()}.", question_terms=kg.query_terms(question))
    checks = {i["check"] for f in verification["findings"] for i in f["issues"]}
    assert "NUMBER_WITHOUT_SOURCE" not in checks
    assert "[UNSUPPORTED NUMBER: 3050]" not in verification["answer"]


def test_coverage_distinguishes_unretrieved_graph_methods_from_absent_knowledge(tmp_path,
                                                                                 monkeypatch):
    db = build(tmp_path, monkeypatch)
    evidence = [kg.Evidence("P", 0, 67, TEXT[:67], "sentence")]
    note = kg.coverage_note(db, evidence)
    assert "Corpus coverage" in note and "flashattention" in note.casefold()
    assert "flashattention-2" in note.casefold()
    assert "not retrieved for this question" in note
    assert "absent knowledge" in note
    assert "not in the corpus" not in note


def test_insufficient_evidence_is_reported_without_fabricating(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)

    def fake(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None):
        return json.dumps({"objective": "x", "subquestions": ["What is the boiling point of "
                                                            "benzene at sea level?"],
                           "missing": [], "requirements": [], "constraints": [],
                           "variables": []})

    monkeypatch.setattr(kg, "llm_chat", fake)
    result = kg.reason(db, "Develop a strategy for the boiling point of benzene on an unknown "
                           "mountain range.", url="unused")
    assert result["route"] == "pipeline"
    assert result["status"] == "INSUFFICIENT"
    assert result["answer"] is None
    assert result["model_calls"] == 1                     # no synthesis call without evidence


def test_reported_x002_offset_is_flagged_when_the_passage_does_not_support_the_finding(
        tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    x002_text = ("For each model, we set the maximum number of in-context examples to "
                 "[0, 1, 2, 4, 8, 16] and fit as many in-context examples as possible "
                 "within the context window.")
    x002 = kg.Evidence("X002", 325638, 325801, x002_text, "sentence")
    question = ("Develop an evidence-grounded strategy for running a 4B language model on "
                "an NVIDIA RTX 3050 with 6 GB VRAM.")
    finding = ("KV-cache quantization to 2 bits lets a 4B model fit in 6 GB VRAM "
               f"{x002.cite()}.")
    verification = kg.verify_reasoning(
        db, {"findings": [{"kind": "DIRECT", "text": finding}]},
        [x002], {}, [], {}, "", question_terms=kg.query_terms(question))
    checked = verification["findings"][0]
    assert any(i["check"] == "CITATION_PASSAGE_MISMATCH"
               and i["paper_id"] == "X002" and i["start"] == 325638
               for i in checked["issues"])
    assert checked["kind"] == "ASSUMPTION"       # a mismatched citation is not direct support
    assert "[UNSUPPORTED: citation passage mismatch]" in checked["text"]
    assert verification["counts"]["flagged"] == 1

    valid, invalid, _checked, findings = kg.validate_answer(finding, [x002],
                                                            kg.query_terms(question))
    assert valid == [("X002", 325638, 325801)] and not invalid
    assert findings[0]["issues"][0]["check"] == "CITATION_PASSAGE_MISMATCH"
    assert "[UNSUPPORTED: citation passage mismatch]" in kg.mark_unsupported(finding, findings)
