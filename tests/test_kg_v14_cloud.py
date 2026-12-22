"""KG-14 checks: optional cloud synthesis backend, exact-payload approval and privacy bounds.

The cloud endpoint and the local endpoint are stand-ins speaking the Ollama chat contract;
the graph is a temporary database, never the production graph.
"""
import hashlib
import json
import threading
import urllib.error
import urllib.request
import uuid

import pytest

import kg
import ui

TEXT = (
    "FlashAttention uses tiling to reduce memory reads between HBM and SRAM. "
    "KV cache quantization stores keys and values in lower precision at long context. "
    "Long context inference with a KV cache needs memory accounting.\n"
)


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(kg, "_REGIONS", {})
    (tmp_path / "P.txt").write_text(TEXT, encoding="utf-8")
    db = kg.connect(tmp_path / "kg.sqlite3")
    kg.integrate(db, "P", "Paper", TEXT, str(tmp_path / "P.txt"),
                 hashlib.sha256(TEXT.encode()).hexdigest(), "TEST",
                 [("method", "FlashAttention", 0, 14, 0.9)], [],
                 "2026-12-12T00:00:00+00:00")
    return db


def serve(db_path):
    httpd = ui.Server(("127.0.0.1", 0), {"db": str(db_path)})
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(url, fields_list):
    boundary = uuid.uuid4().hex
    chunks = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
              f"{v}\r\n".encode() for k, v in fields_list]
    chunks.append(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(url, data=b"".join(chunks), method="POST",
                                     headers={"Content-Type":
                                              f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def test_cloud_call_is_blocked_without_exact_payload_approval(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "test-key")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "http://127.0.0.1:9/api/chat")
    messages = [{"role": "user", "content": "q"}]
    budget = kg.new_cloud_budget()
    calls = []
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: calls.append(1) or "x")

    with pytest.raises(kg.ApprovalRequired) as exc:
        kg.synthesis_chat(db, messages, backend="cloud", approve=None, budget=budget)
    assert calls == []
    assert exc.value.info["payload_sha256"] == hashlib.sha256(
        kg.chat_payload(messages, kg.LLM_CLOUD_MODEL, kg.LLM_CLOUD_MAX_TOKENS)).hexdigest()

    # A hash for a different payload is not approval of this one.
    with pytest.raises(kg.ApprovalRequired):
        kg.synthesis_chat(db, messages, backend="cloud",
                          approve=kg.payload_approver(["0" * 64]), budget=budget)
    assert calls == []

    # Approving this exact payload sends once; the same payload is replayed, not resent.
    approve = kg.payload_approver([exc.value.info["payload_sha256"]])
    raw, meta = kg.synthesis_chat(db, messages, backend="cloud", approve=approve,
                                  budget=budget)
    assert raw == "x" and calls == [1] and meta["call_number"] == 1
    raw2, meta2 = kg.synthesis_chat(db, messages, backend="cloud", approve=None,
                                    budget=budget)
    assert raw2 == "x" and calls == [1] and meta2.get("cached") is True


def test_local_never_falls_back_to_cloud_and_cloud_requires_a_key(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "")
    monkeypatch.setattr(kg, "llm_chat", lambda *a, **k: pytest.fail("no network call"))

    def local(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None, **kw):
        assert kw.get("api_key") is None
        return "local"

    monkeypatch.setattr(kg, "llm_chat", local)
    raw, meta = kg.synthesis_chat(db, [{"role": "user", "content": "q"}], backend="local")
    assert raw == "local" and meta["backend"] == "local"

    with pytest.raises(kg.ExtractionError, match="CLOUD_API_KEY_MISSING"):
        kg.synthesis_chat(db, [{"role": "user", "content": "q"}], backend="cloud")


def test_cloud_limits_and_provider_error_leave_the_graph_unchanged(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    before = hashlib.sha256((tmp_path / "kg.sqlite3").read_bytes()).hexdigest()
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "test-key")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "http://127.0.0.1:9/api/chat")
    monkeypatch.setattr(kg, "LLM_CLOUD_MAX_CALLS", 1)
    monkeypatch.setattr(kg, "LLM_CLOUD_MAX_TOKENS", 64)
    messages = [{"role": "user", "content": "q"}]
    info = kg.cloud_payload_info(messages)
    assert info["num_predict"] == 64 and info["max_calls"] == 1
    budget = kg.new_cloud_budget()
    approve = kg.payload_approver([info["payload_sha256"]])

    def down(messages, **kw):
        raise kg.ExtractionError("LLM_UNAVAILABLE:cloud:HTTP 503")

    monkeypatch.setattr(kg, "llm_chat", down)
    with pytest.raises(kg.ExtractionError, match="HTTP 503"):
        kg.synthesis_chat(db, messages, backend="cloud", approve=approve, budget=budget)
    # The failed call consumed its bound and the graph is unchanged.
    with pytest.raises(kg.ExtractionError, match="CLOUD_CALL_LIMIT"):
        kg.synthesis_chat(db, messages, backend="cloud", approve=approve, budget=budget)
    assert hashlib.sha256((tmp_path / "kg.sqlite3").read_bytes()).hexdigest() == before


def test_cloud_call_sends_credential_as_header_and_reports_usage(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    seen = {}

    def fake(messages, url, model, num_predict=None, api_key=None, timeout=None,
             metadata=None):
        seen.update({"url": url, "model": model, "num_predict": num_predict,
                     "api_key": api_key, "timeout": timeout})
        metadata.update({"model": model, "prompt_tokens": 10, "completion_tokens": 5,
                         "total_tokens": 15, "latency_s": 0.5})
        return '{"findings": [], "answer": "ok [P:0-10]", "missing": [], "conflicts": []}'

    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "secret-key")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "https://cloud.invalid/api/chat")
    monkeypatch.setattr(kg, "LLM_CLOUD_MODEL", "cloud-model")
    monkeypatch.setattr(kg, "LLM_CLOUD_TIMEOUT", 33)
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "llm_chat", fake)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    info = kg.cloud_payload_info(messages, 100)
    raw, meta = kg.synthesis_chat(db, messages, backend="cloud", num_predict=100,
                                  approve=kg.payload_approver([info["payload_sha256"]]))
    assert raw.startswith('{"findings"')
    assert seen == {"url": "https://cloud.invalid/api/chat", "model": "cloud-model",
                    "num_predict": 100, "api_key": "secret-key", "timeout": 33}
    assert meta["total_tokens"] == 15 and meta["budget_tokens"] == 15
    assert "secret-key" not in json.dumps(meta)


def test_ui_shows_exact_payload_then_sends_only_after_approval(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    db.close()
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "test-key")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "http://127.0.0.1:1/api/chat")
    monkeypatch.setattr(kg, "LLM_CLOUD_MODEL", "cloud-model")
    sent = []

    def fake_local(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None, **kw):
        if "You plan how" in messages[0]["content"]:
            return json.dumps({"objective": "o", "requirements": [], "constraints": [],
                               "variables": [], "missing": [],
                               "subquestions": ["How does tiling reduce memory traffic?"]})
        sent.append({"messages": messages, "url": url, "model": model, "key": kw.get("api_key")})
        ids = __import__("re").findall(r'id="([^"]+)"', messages[-1]["content"])
        cite = ids[0] if ids else "P:0-10"
        return json.dumps({"findings": [{"kind": "DIRECT", "text": f"Tiling helps [{cite}]"}],
                           "answer": f"Tiling helps [{cite}].", "missing": [],
                           "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", fake_local)
    httpd, base = serve(tmp_path / "kg.sqlite3")
    question = "Explain how FlashAttention reduces memory bottlenecks while preserving exact attention."
    try:
        # 1) Request cloud without approval: nothing sent, exact payload shown.
        status, page = post(base + "/ask", [("q", question), ("mode", "reason"),
                                            ("backend", "cloud")])
        assert status == 200 and sent == []
        assert "Cloud synthesis awaits explicit approval" in page
        assert "Exact evidence payload that would be transmitted" in page
        assert "FlashAttention uses tiling" in page            # evidence shown in the payload
        assert "cloud-model" in page
        import re
        digest = re.search(r'name="approve_payload" value="([0-9a-f]{64})"', page).group(1)

        # 2) A stale/wrong hash sends nothing.
        status, page2 = post(base + "/ask", [
            ("q", question), ("mode", "reason"), ("backend", "cloud"),
            ("approve_payload", "0" * 64)])
        assert sent == [] and "different payload" in page2

        # 3) Approving the shown payload sends exactly once with the credential header.
        status, page3 = post(base + "/ask", [
            ("q", question), ("mode", "reason"), ("backend", "cloud"),
            ("approve_payload", digest)])
        assert status == 200 and len(sent) == 1
        assert sent[0]["url"] == "http://127.0.0.1:1/api/chat"
        assert sent[0]["model"] == "cloud-model" and sent[0]["key"] == "test-key"
        payload_text = json.dumps(sent[0]["messages"])
        assert question in payload_text and "FlashAttention uses tiling" in payload_text
        assert "Cloud synthesis awaits explicit approval" not in page3
        assert "cloud-model" in page3 and "Backend" in page3
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ui_cloud_solve_requires_approval_per_call(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    db.close()
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "test-key")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "http://127.0.0.1:1/api/chat")
    sent = []

    def fake(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None, **kw):
        if "You plan how" in messages[0]["content"]:
            return json.dumps({"objective": "o", "requirements": [], "constraints": [],
                               "variables": [], "missing": [],
                               "subquestions": ["How does tiling reduce memory traffic?"]})
        sent.append(len(sent) + 1)
        return json.dumps({"findings": [{"kind": "DIRECT", "text": "Tiling helps [P:0-10]"}],
                           "answer": "Tiling helps [P:0-10].", "missing": [], "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", fake)
    httpd, base = serve(tmp_path / "kg.sqlite3")
    question = "Explain how FlashAttention reduces memory bottlenecks while preserving exact attention."
    try:
        status, page = post(base + "/ask", [("q", question), ("mode", "solve"),
                                            ("backend", "cloud")])
        assert "Cloud synthesis awaits explicit approval" in page and sent == []
        import re
        digest = re.search(r'name="approve_payload" value="([0-9a-f]{64})"', page).group(1)
        status, page = post(base + "/ask", [
            ("q", question), ("mode", "solve"), ("backend", "cloud"),
            ("approve_payload", digest)])
        assert status == 200 and len(sent) >= 1
        assert "Solve" in page and "cloud calls" in page
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cli_approver_requires_exact_hash_or_interactive_yes():
    info = {"endpoint": "https://cloud.invalid/api/chat", "model": "m",
            "payload_sha256": "a" * 64, "payload_bytes": 10, "call_number": 1,
            "max_calls": 4, "payload": "{}"}
    assert kg.cli_approver(["a" * 64], False)(info) is True
    assert kg.cli_approver(["b" * 64], False)(info) is False
    assert kg.cli_approver([], False)(info) is False
    assert kg.payload_approver(["a" * 63])(info) is False      # truncation is not approval


def test_prepared_reason_is_reused_for_cloud_approval_without_a_second_plan(tmp_path,
                                                                            monkeypatch):
    db = build(tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "k")
    calls = []

    def local(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None, **kw):
        calls.append(messages[0]["content"])
        if "You plan how" in messages[0]["content"]:
            return json.dumps({"objective": "o", "requirements": [], "constraints": [],
                               "variables": [], "missing": [],
                               "subquestions": ["How does tiling reduce memory traffic?"]})
        import re
        ids = re.findall(r'id="([^"]+)"', messages[-1]["content"])
        cite = ids[0] if ids else "P:0-10"
        return json.dumps({"findings": [{"kind": "DIRECT", "text": f"Tiling helps [{cite}]"}],
                           "answer": f"Tiling helps [{cite}].", "missing": [],
                           "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", local)
    q = "Explain how FlashAttention reduces memory bottlenecks while preserving exact attention."
    prep = kg.prepare_reason(db, q)
    plan_calls = len(calls)
    info = kg.cloud_payload_info(prep["messages"])
    result = kg.reason(db, q, backend="cloud",
                       approve=kg.payload_approver([info["payload_sha256"]]), prepared=prep)
    assert result["status"] == "OK" and result["usage"]["backend"] == "cloud"
    assert result["usage"]["payload_sha256"] == info["payload_sha256"]
    plans = [c for c in calls if "You plan how" in c]
    assert len(plans) == 1, "approval reuses the prepared payload, no second plan"


def test_cli_reason_command_preview_exits_3_without_sending(tmp_path, monkeypatch):
    db = build(tmp_path, monkeypatch)
    db.close()
    monkeypatch.setattr(kg, "CLOUD_CACHE", {})
    monkeypatch.setattr(kg, "LLM_CLOUD_API_KEY", "k")
    monkeypatch.setattr(kg, "LLM_CLOUD_URL", "http://127.0.0.1:1/api/chat")
    calls = []

    def local(messages, url=kg.LLM_URL, model=kg.LLM_MODEL, num_predict=None, **kw):
        if kw.get("api_key"):
            calls.append("cloud")
            return "{}"
        calls.append("local")
        if "You plan how" in messages[0]["content"]:
            return json.dumps({"objective": "o", "requirements": [], "constraints": [],
                               "variables": [], "missing": [],
                               "subquestions": ["How does tiling reduce memory traffic?"]})
        return json.dumps({"findings": [], "answer": "x", "missing": [], "conflicts": []})

    monkeypatch.setattr(kg, "llm_chat", local)
    import io, contextlib
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = kg.main(["--db", str(tmp_path / "kg.sqlite3"), "reason", "--backend", "cloud",
                        "Explain how FlashAttention reduces memory bottlenecks."])
    assert code == 3 and "cloud" not in calls
    payload = json.loads(out.getvalue())
    assert payload["approval_required"] is True and payload["payload_sha256"]
    assert "FlashAttention uses tiling" in payload["payload"]
