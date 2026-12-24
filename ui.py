#!/usr/bin/env python3
"""KG-04: minimal local browser interface over kg.py.

A thin HTTP layer over the existing product. Ingestion, retrieval, citation validation and
the SQLite schema are kg.py's; nothing here re-implements them, opens a second database
format, or calls the network except the two local services the graph already uses.

    python3 ui.py                      # http://127.0.0.1:8765 on knowledge_graph.sqlite3
    python3 ui.py --db /tmp/copy.sqlite3 --port 8800

Binds to 127.0.0.1 by default. There is no authentication: it is a local operator tool.
"""
import argparse
import html
import json
import os
import re
import shutil
import socket
import sys
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import kg

MAX_UPLOAD = 60 * 1024 * 1024
INGEST_LOCK = threading.Lock()   # one writer in this process; SQLite's lock covers other processes
SOLVE_LOCK = threading.Lock()    # one interactive solve at a time; a second submission is refused
CLOUD_PENDING = {}               # (question, mode) -> exact payload hash shown for approval
e = html.escape
STYLE = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
SCRIPT = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")


# ---------------------------------------------------------------- synthesis usage and cloud approval

def usage_html(result):
    """Model, backend, latency and token usage of one synthesis result."""
    usage = result.get("usage") or {}
    backend = result.get("backend") or usage.get("backend") or "local"
    model = result.get("model") or usage.get("model") or "unknown"
    parts = [f"Backend <b>{e(str(backend))}</b>", f"model <code>{e(str(model))}</code>"]
    if usage.get("latency_s") is not None:
        parts.append(f"model latency <b>{e(str(usage['latency_s']))}</b> s")
    if usage.get("total_tokens") is not None:
        parts.append(f"tokens <b>{usage.get('prompt_tokens')}</b> prompt + "
                     f"<b>{usage.get('completion_tokens')}</b> completion = "
                     f"<b>{usage['total_tokens']}</b>")
    elif usage.get("budget_tokens") is not None:
        parts.append(f"cloud tokens used so far <b>{usage['budget_tokens']}</b>")
    if usage.get("call_number"):
        parts.append(f"cloud calls <b>{usage['call_number']}</b>/"
                     f"{usage.get('max_calls')}")
    if usage.get("cached"):
        parts.append("replayed from an approved payload (not re-transmitted)")
    if usage.get("payload_sha256"):
        parts.append(f"payload <code>{e(usage['payload_sha256'][:16])}…</code>")
    return " · ".join(parts)


def cloud_approval_html(db, question, mode, info, changed=False):
    """The exact payload that would be transmitted to the cloud, and the approval form.

    Nothing is sent until this form is submitted; the submitted hash must match this payload.
    """
    messages = info.get("messages") or []
    rendered = "".join(
        f'<p class="meta"><b>{e(str(m.get("role", "message")))}</b></p>'
        f'<pre>{e(str(m.get("content", "")))}</pre>' for m in messages)
    warning = ('<p class="banner warn" role="status">The local preparation produced a '
               'different payload than the one you approved; review and approve this exact '
               'payload, or cancel. Nothing was transmitted.</p>' if changed else "")
    title = "Scientific reasoning" if mode == "reason" else "Solve"
    return (
        f'<section id="cloud-approval"><h2>Cloud synthesis approval — {e(title)}</h2>'
        + warning +
        '<p class="note">The local retrieval pipeline has run. The payload below is the '
        'exact request that would be sent to Ollama Cloud, including the question and the '
        'retrieved evidence passages. No full document, database or credential is included.</p>'
        f'<p><b>Question:</b> {e(question)}</p>'
        f'<p class="meta">Endpoint <code>{e(info["endpoint"])}</code> · model '
        f'<code>{e(info["model"])}</code> · payload <b>{info["payload_bytes"]}</b> bytes · '
        f'SHA-256 <code>{e(info["payload_sha256"])}</code> · cloud call '
        f'{info["call_number"]} of at most {info["max_calls"]}</p>'
        '<h3 id="payload-title">Exact evidence payload that would be transmitted</h3>'
        '<div class="payload" role="region" aria-labelledby="payload-title" tabindex="0">'
        + rendered +
        '</div><details><summary class="cite">Exact JSON request body (credential header excluded)'
        f'</summary><pre>{e(info["payload"])}</pre></details>'
        '<form method="post" action="/ask" enctype="multipart/form-data" '
        'data-pending="Sending the approved payload to Ollama Cloud and verifying the answer">'
        f'<input type="hidden" name="q" value="{e(question)}">'
        f'<input type="hidden" name="mode" value="{e(mode)}">'
        '<input type="hidden" name="backend" value="cloud">'
        f'<input type="hidden" name="approve_payload" value="{e(info["payload_sha256"])}">'
        '<button type="submit">Approve and send this exact payload</button>'
        ' <a href="/">Cancel — send nothing</a>'
        '<p class="note">Approval applies only to this payload. Any subsequent cloud call '
        'shows its own payload and requires its own approval. Your API key is read from '
        '<code>KG_CLOUD_LLM_API_KEY</code> and is never displayed or logged.</p></form>'
        '</section>')


# ---------------------------------------------------------------- service availability

def gliner_status():
    url = kg.GLINER_ENDPOINT
    try:
        socket.create_connection((urlsplit(url).hostname, urlsplit(url).port or 80),
                                 timeout=3).close()
    except OSError as exc:
        return {"name": "GLiNER2 extractor", "ok": False, "endpoint": url,
                "detail": f"unreachable ({exc.__class__.__name__}); ingestion is disabled. "
                          f"Start it:\n{kg.gliner_restore_command()}"}
    return {"name": "GLiNER2 extractor", "ok": True, "endpoint": url,
            "detail": f"listening; labels {', '.join(kg.GLINER_LABELS)}, floor {kg.GLINER_FLOOR}"}


def llm_status():
    url = kg.LLM_URL
    tags = url.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        with urllib.request.urlopen(tags, timeout=3) as response:
            models = [m.get("name") for m in json.loads(response.read())["models"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        return {"name": "Ollama (local LLM)", "ok": False, "endpoint": url,
                "detail": f"unreachable ({exc.__class__.__name__}); questions cannot be "
                          f"answered, evidence retrieval still works"}
    if kg.LLM_MODEL not in models:
        return {"name": "Ollama (local LLM)", "ok": False, "endpoint": url,
                "detail": f"server up but model {kg.LLM_MODEL} is not installed; "
                          f"available: {', '.join(models)}"}
    return {"name": "Ollama (local LLM)", "ok": True, "endpoint": url,
            "detail": f"{kg.LLM_MODEL} available"}


def semantic_status(db_path):
    """The semantic index as the page shows it: model, coverage, and whether it can be extended.

    Pending work is not computed here: counting it reads every paper's text, and the page is
    refreshed on every question. `kg.py index-status` reports it.
    """
    path = db_file(db_path)
    if not path.exists():
        return {"name": "Semantic index", "ok": False, "endpoint": str(path),
                "detail": "graph file not found; nothing was created"}
    db = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
    try:
        status = kg.index_status(db)
    except sqlite3.Error as exc:
        return {"name": "Semantic index", "ok": False, "endpoint": str(path), "detail": str(exc)}
    finally:
        db.close()
    interpreter = Path(os.environ.get("KG_EMBED_PYTHON") or sys.executable)
    if not status["model"]:
        return {"name": "Semantic index", "ok": False, "endpoint": kg.EMBED_MODEL_DEFAULT,
                "detail": "no embeddings yet; lexical and graph retrieval are unaffected. "
                          "Build it with `python3 kg.py index`."}
    runtime = interpreter.exists()
    return {"name": "Semantic index", "ok": runtime, "endpoint": status["model"],
            "detail": (f"{status['sentences_indexed']} sentences · "
                       f"{status['claims_indexed']} of {status['claims']} body claims embedded · "
                       f"embedder {interpreter}" + ("" if runtime else " (missing)")
                       + " · CPU, local model cache")}


def db_file(db_path):
    path = Path(db_path)
    return path if path.is_absolute() else kg.ROOT / path


def db_status(db_path):
    path = db_file(db_path)
    name = {"name": "SQLite graph", "endpoint": str(path)}
    if not path.exists():
        return {**name, "ok": False, "detail": "file not found; nothing was created"}
    try:
        # Read-only: a health probe must never create or migrate a database.
        db = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
        try:
            papers = db.execute("SELECT count(*) FROM papers").fetchone()[0]
            check = db.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            db.close()
    except sqlite3.Error as exc:
        return {**name, "ok": False, "detail": f"{exc}"}
    if check != "ok":
        return {**name, "ok": False, "detail": f"integrity check: {check}"}
    return {**name, "ok": True, "detail": f"{papers} papers, readable, integrity ok"}


# ---------------------------------------------------------------- upload validation

def multipart_all(content_type, body):
    """{field: [(filename or None, bytes), ...]} preserving repeated fields."""
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("expected multipart/form-data")
    head = b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n"
    message = BytesParser(policy=HTTP).parsebytes(head + body)
    if not message.is_multipart():
        raise ValueError("malformed multipart body")
    out = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            out.setdefault(name, []).append((part.get_filename(),
                                             part.get_payload(decode=True) or b""))
    return out


def multipart_parts(content_type, body):
    """{field: (filename or None, bytes)} from one multipart/form-data body."""
    return {name: values[-1] for name, values in multipart_all(content_type, body).items()}


def validate_upload(filename, data):
    """Reject what would fail later, before any extraction work or file write happens."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError("only .pdf files are accepted")
    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_UPLOAD:
        raise ValueError(f"file is larger than {MAX_UPLOAD // 2**20} MB")
    if not data.startswith(b"%PDF-"):
        raise ValueError("not a PDF: the %PDF- header is missing")


# ---------------------------------------------------------------- page fragments

def services_html(db_path):
    cards = []
    for status in (gliner_status(), llm_status(), semantic_status(db_path), db_status(db_path)):
        state = "available" if status["ok"] else "unavailable"
        cards.append(
            f'<li class="svc {state}"><span class="dot" aria-hidden="true"></span>'
            f'<b>{e(status["name"])}</b> — <b>{state}</b><br>'
            f'<code>{e(status["endpoint"])}</code><br>'
            f'<span class="detail">{e(status["detail"])}</span></li>')
    return '<ul class="services">' + "".join(cards) + "</ul>"


# Verified against admitted title pages and local arXiv records. papers.title is
# only the first nonblank line of a PDF, not bibliographic metadata.
VERIFIED_TITLES = {
    "R030": "OPT: Open Pre-trained Transformer Language Models",
    "X001": "The Pile: An 800GB Dataset of Diverse Text for Language Modeling",
    "X002": "Holistic Evaluation of Language Models",
    "PDF:b3bcdada6c8c4fa5": "Model Alignment as Prospect Theoretic Optimization",
    "ARXIV:2305.18290": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    "ARXIV:2205.14135": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    "ARXIV:2307.08691": "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
    "ARXIV:2402.02750": "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
    "ARXIV:2210.17323": "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
    "ARXIV:2309.06180": "Efficient Memory Management for Large Language Model Serving with PagedAttention",
}


def paper_titles(db):
    titles = VERIFIED_TITLES.copy()
    if kg.has_acquisitions(db):
        for pid, title in db.execute(
                "SELECT p.paper_id, a.title FROM acquisitions a JOIN papers p"
                " ON p.paper_id=a.paper_id WHERE a.state='integrated' AND a.title IS NOT NULL"):
            if title.strip():
                titles[pid] = title.strip()
    return titles


def paper_rows(db):
    titles = paper_titles(db)
    rows = db.execute(
        "SELECT p.paper_id, p.chars, p.extraction, p.assertion_status, p.ingested_at,"
        " p.pdf_sha256 IS NOT NULL,"
        " (SELECT count(*) FROM mentions m WHERE m.paper_id=p.paper_id),"
        " (SELECT count(*) FROM relations r WHERE r.paper_id=p.paper_id),"
        " (SELECT count(*) FROM claims c WHERE c.paper_id=p.paper_id),"
        " r.status, r.done, r.total, r.rejected, r.detail"
        " FROM papers p LEFT JOIN claim_runs r ON r.paper_id=p.paper_id"
        " ORDER BY p.ingested_at, p.paper_id")
    return [(pid, titles.get(pid, pid), *rest) for pid, *rest in rows]


def stats_html(db, rows):
    s = kg.stats(db)
    totals = "".join(f'<tr><th scope="row">{e(k.replace("_", " "))}</th><td>{v}</td></tr>'
                     for k, v in s.items() if k != "documents")
    docs = "".join(
        f'<tr><td>{e(pid)}</td><td>{e(title)}</td>'
        f'<td>{chars}</td><td>{mentions}</td><td>{relations}</td><td>{claims}</td></tr>'
        for pid, title, chars, _, _, _, _, mentions, relations, claims, *_ in rows)
    q = kg.queue_summary(db)
    pct = round(100 * q["chunks_done"] / q["chunks_total"]) if q["chunks_total"] else 0
    index = kg.index_status(db) if kg.has_embeddings(db) else None
    embedding = ""
    if index:
        embedding = (
            '<br><b>Semantic index</b> — '
            + (f'model <code>{e(index["model"])}</code> · '
               f'{index["sentences_indexed"]} sentences · '
               f'{index["claims_indexed"]} of {index["claims"]} body claims embedded'
               if index["model"] else
               'not built yet; lexical and graph retrieval work without it')
            + '<form method="post" action="/index" style="display:inline">'
              '<button type="submit">Index next batch</button></form>')
    progress = (
        f'<div class="card"><b>Corpus enrichment</b><progress aria-label="Chunks processed" '
        f'max="100" value="{pct}"></progress>'
        f'{q["chunks_done"]} of {q["chunks_total"]} chunks processed ({pct}%) · '
        f'{q["claims"]} claims stored · {q["rejected"]} extraction objects rejected<br>'
        + " · ".join(f"{e(k)}: {v}" for k, v in q["states"].items() if v)
        + ("" if any(q["states"].values()) else "no paper scheduled yet")
        + embedding
        + '</div>')
    return (
        '<section id="stats"><h2>Graph statistics</h2>'
        '<p class="note">Run queued claim extraction with <code>python3 kg.py claims-run</code>.</p>'
        + progress +
        f'<table><caption>Totals</caption><tbody>{totals}</tbody></table>'
        "<table><caption>Per paper</caption><thead><tr><th>paper</th><th>title</th>"
        "<th>chars</th><th>mentions</th><th>relations</th><th>claims</th></tr></thead>"
        f"<tbody>{docs}</tbody></table>"
        '<p class="note">Every mention and relation is an <b>UNVERIFIED_EXTRACTED</b> '
        "assertion with canonical character offsets, not a fact.</p></section>")


def control(pid, run_status, action, label):
    return ('<form method="post" action="/claims" enctype="multipart/form-data" style="display:inline">'
            f'<input type="hidden" name="paper" value="{e(pid)}">'
            f'<input type="hidden" name="action" value="{e(action)}">'
            f'<button type="submit">{e(label)}</button></form> ')


def run_cell(pid, run_status, done, total, rejected, detail):
    """One paper's enrichment state: ingestion is separate from extraction, always."""
    if run_status is None:
        return ("<b>not scheduled</b><br>" + control(pid, run_status, "enqueue", "Schedule"))
    finished = len([i for i in str(done or "").split(",") if i.strip().isdigit()])
    state = (f'<b class="state {e(run_status)}">{e(run_status)}</b> {finished}/{total or "?"} chunks'
             f' · {rejected or 0} rejected')
    if detail and run_status in ("FAILED", "PAUSED"):
        state += f'<br><span class="detail">{e(str(detail)[:200])}</span>'
    if run_status in ("PENDING", "RUNNING"):
        state += "<br>" + control(pid, run_status, "pause", "Pause")
        state += control(pid, run_status, "next", "Extract next chunk")
    elif run_status == "PAUSED":
        state += "<br>" + control(pid, run_status, "resume", "Resume")
    elif run_status == "FAILED":
        state += "<br>" + control(pid, run_status, "resume", "Retry")
    return state


def papers_html(rows):
    if not rows:
        return ('<section id="papers"><h2>Paper library</h2><p>No papers yet. Add a PDF above '
                'or <a href="/#discovery">search arXiv</a> to build your evidence base.</p></section>')
    body = ""
    for (pid, title, chars, extraction, status, ingested, has_pdf, mentions, relations,
         claims, run_status, done, total, rejected, detail) in rows:
        try:
            stamp = datetime.fromisoformat(ingested)
        except ValueError:
            stamp = None
        date = '<span class="note">Date unavailable</span>'
        if stamp and stamp.tzinfo:
            utc = stamp.astimezone(timezone.utc)
            date = f'<time class="note" datetime="{utc.isoformat()}">{utc.date()} UTC</time>'
        body += (
            f'<tr data-claims="{claims}"><td><strong>{e(title)}</strong><details><summary><code>{e(pid)}</code></summary>'
            f'{mentions} mentions / {relations} relations<br>Model: <code>{e(extraction)}</code>'
            f'<br>{e(status)}</details></td>'
            f'<td>{"ingested · pdf stored" if has_pdf else "ingested · text only"}'
            f'<br>{date}</td>'
            f'<td><a href="/claims?paper={quote(pid)}">{claims} claims</a></td>'
            f'<td>{run_cell(pid, run_status, done, total, rejected, detail)}</td></tr>')
    return (
        '<section id="papers"><h2>Paper library</h2>'
        '<p class="note">Papers are searchable as soon as they’re integrated. Claim extraction runs separately.</p>'
        '<label>Sort by <select id="sort-papers"><option value="date">Integration date · newest first</option>'
        '<option value="title">Publication title · A–Z</option>'
        '<option value="claims">Claim count · highest first</option></select></label>'
        '<table><thead><tr><th>Publication</th><th>Full text / integrated</th><th>Claims</th>'
        '<th>Claim extraction</th></tr></thead>'
        f"<tbody>{body}</tbody></table></section>")


def forms_html(question, mode, backend):
    return f"""
<section id="ask"><h2>Research</h2>
<form method="post" action="/ask" enctype="multipart/form-data" data-pending="Retrieving evidence and calling the local model">
  <label for="question">Ask a question</label>
  <textarea id="question" name="q" rows="3" required placeholder="How does KTO differ from DPO?">{e(question)}</textarea>
  <div class="tools">
    <fieldset><legend>Mode</legend>
      <label><input type="radio" name="mode" value="standard" {'checked' if mode == 'standard' else ''}>Fast</label>
      <label><input type="radio" name="mode" value="reason" {'checked' if mode == 'reason' else ''}>Reasoning</label>
      <label><input type="radio" name="mode" value="solve" {'checked' if mode == 'solve' else ''}>Solve</label>
    </fieldset>
    <label>Backend <select name="backend" data-default="{e(backend)}">
      <option value="local">Local</option>
      <option value="cloud" {'selected' if backend == 'cloud' and mode != 'standard' else ''}>Cloud</option>
    </select></label>
    <button type="submit">Ask</button>
  </div>
  <p id="hint" class="note" aria-live="polite">Fast uses local synthesis only. Cloud requires Reasoning or Solve and exact payload approval.</p>
</form>
<details><summary>How the research modes work</summary>
<p>Fast retrieves graph and text evidence for a direct answer. Reasoning breaks down complex
questions, computes bounded arithmetic and checks findings. Simple questions take the fast path.</p>
<p>Solve (knowledge expansion) also identifies gaps and searches arXiv. No publication is
acquired without explicit selection and approval. Local synthesis never falls back to Cloud.</p>
<p>A validated reference matches a retrieved passage. It does not prove that the passage
supports the conclusion. Extracted claims and model inferences are not confirmed facts.</p></details>
</section>
<section id="ingest"><details><summary>Add a paper</summary>
<form method="post" action="/ingest" enctype="multipart/form-data" data-pending="Ingesting PDF and extracting entities">
  <label>PDF file <input type="file" name="file" accept="application/pdf,.pdf" required></label>
  <button type="submit">Ingest PDF</button>
  <p class="note">Maximum {MAX_UPLOAD // 2**20} MB. Duplicate PDFs and duplicate text are refused.
  Failed extraction leaves the graph untouched.</p>
</form></details></section>
<section id="entities"><h2>Entity search</h2>
<form method="get" action="/search">
  <label>Entity <input type="text" name="q" size="40" required placeholder="The Pile"></label>
  <button type="submit">Search</button>
</form></section>"""


def page_html(db_path, db, banner=None, extra="", discovery=False, topic="", view="ask",
              question="", mode="standard", backend=None):
    banner_html = ""
    if banner:
        kind, text = banner
        banner_html = f'<p class="banner {kind}" role="status">{text}</p>'
    services = services_html(db_path)
    unavailable = services.count('class="svc unavailable"')
    health = f"{unavailable} unavailable" if unavailable else "All available"
    rows = paper_rows(db)
    recent = "".join(
        f'<li><a href="/claims?paper={quote(r[0])}">{e(r[1])}</a><span>{r[9]} claims</span></li>'
        for r in reversed(rows[-3:]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Foundational AI · Research workspace</title>
<style>{STYLE}</style></head><body>
<a class="skip" href="#workspace">Skip to workspace</a>
<header><h1><svg aria-hidden="true" viewBox="0 0 32 32" width="30" height="30">
<path d="M5 16L18 5L27 22L5 16L13 28L18 5" fill="none" stroke="currentColor" stroke-width="2"/>
<circle cx="5" cy="16" r="4"/><circle cx="18" cy="5" r="4"/><circle cx="27" cy="22" r="4"/>
<circle cx="13" cy="28" r="3"/></svg>Foundational AI <span>Knowledge graph</span></h1>
<a class="health {'warn' if unavailable else 'ok'}" href="/#services">System: {health}</a></header>
<div class="layout"><nav aria-label="Workspace">
<a href="/#ask">Research</a>
<a href="/#papers">Paper library</a>
<a href="/#discovery">Discovery</a>
<hr>
<a href="/#entities">Entities</a>
<a href="/claims">Claims</a>
<hr>
<a href="/#stats">Processing &amp; stats</a>
<a href="/#services">System</a>
</nav>
<main id="workspace" tabindex="-1" data-view="{e(view)}">
{banner_html}
{forms_html(question, mode, backend or kg.REASON_BACKEND)}
{extra}
<section id="recent"><h3>Recent papers <span class="note">{len(rows)} in library</span></h3>
<ul>{recent}</ul><a href="/#papers">{'View paper library' if rows else 'Add your first PDF'}</a></section>
{papers_html(rows)}
{discovery_html(db, None, topic) if discovery else ""}
{stats_html(db, rows)}
<section id="services"><h2>System · Service availability</h2>
<p class="note">Graph <code>{e(str(db_file(db_path)))}</code></p>{services}</section>
<div id="busy" hidden role="status"></div>
</main></div>
<script>{SCRIPT}</script>
</body></html>"""


# ---------------------------------------------------------------- answer + evidence

def answer_html(db, result, question):
    evidence = result["evidence"]
    index = {ev.key: i for i, ev in enumerate(evidence)}
    valid = {(p, int(s), int(t)) for p, s, t in result.get("valid_citations", [])}

    def link(match):
        key = (match.group(1), int(match.group(2)), int(match.group(3)))
        i = index.get(key)
        return (f'<a class="cite" href="#ev{i}">{match.group(0)}</a>'
                if i is not None else match.group(0))

    titled = paper_titles(db)
    body = kg.CITATION.sub(link, e(result["answer"]).strip()) if result.get("answer") else ""
    seeds = "; ".join(result.get("seeds") or []) or "none"
    out = [f'<section id="answer"><h2>Answer</h2><p><b>Q:</b> {e(question)}</p>']
    if result["status"] == "LLM_UNAVAILABLE":
        out.append('<p class="banner warn">No synthesis was produced. Retrieved passages remain available.</p>')
    elif result["status"] != "OK":
        out.append(f'<p class="banner warn">Insufficient evidence: {e(result["detail"])}. '
                   "No model call was made, so nothing is asserted.</p>")
    else:
        out.append(f'<pre>{body}</pre>')
        out.append(
            f'<p class="note">{usage_html(result)}<br>Graph seeds: {e(seeds)}.<br>'
            f'Validated citation references: <b>{len(result.get("valid_citations", []))}</b> · '
            f'unverified, replaced with <code>[UNVERIFIED CITATION]</code>: '
            f'<b>{len(result.get("invalid_citations", []))}</b>.</p>'
            '<p class="note"><b>What a validated reference means:</b> the cited paper id and '
            'character range exist verbatim in the passages retrieved for this question. It is '
            'not proof that the passage entails the sentence: ANSWER is model output over '
            'untrusted text, INFERENCES are the model\'s own reasoning, and nothing here is a '
            'confirmed scientific fact.</p>')
        out.append(check_html(result))
    claims = [ev for ev in evidence if ev.claim]
    if claims:
        out.append(f'<h3>Extracted claims used as evidence ({len(claims)})</h3>'
                   '<p class="note">Structured extraction of the quoted sentence: subject, '
                   "value, baseline and conditions where it states them. The <b>direct "
                   "evidence</b> is the sentence; the claim fields are an automatic reading of "
                   "it, and anything used from those fields is extraction-derived, not an "
                   "experimentally demonstrated result.</p>")
        for ev in claims:
            out.append(claim_card(ev.claim, titled,
                                  anchor=f'#ev{index[ev.key]}', cite=ev.cite()))
    out.append(f'<details id="evidence" open><summary>Evidence ({len(evidence)} passages)</summary>')
    if not evidence:
        out.append('<p>No passage matched the question. Try another term or '
                   '<a href="/#discovery">search arXiv</a>.</p>')
    for i, ev in enumerate(evidence):
        cited = ev.key in valid
        badge = ('<span class="badge">cited · reference validated</span>' if cited
                 else '<span class="badge">retrieved · not cited</span>')
        out.append(
            f'<div class="card" id="ev{i}">'
            f'<div class="meta"><code>{e(ev.paper_id)}</code> · {e(titled.get(ev.paper_id, ""))}'
            f'{badge}<br>canonical offsets <b>{ev.start}–{ev.end}</b> · '
            f'retrieved as <code>{e(ev.source)}</code> from <code>{e(ev.origin)}</code>'
            f' · via <b>{e(ev.via)}</b>'
            + (f' · {e(ev.surface)}' if ev.surface else "") + "</div>"
            f"<pre>\n{e(ev.text)}</pre>"
            + (f'<div class="meta">reading view of the same characters, two-column gutter '
               f're-ordered into reading order; the offsets above still address the canonical '
               f'text</div><pre>{e(ev.body)}</pre>' if ev.view else "")
            + "</div>")
    out.append("</details></section>")
    return "".join(out)


def scientific_answer(text, linked, findings):
    """Style the existing answer sections without changing their text or citation keys."""
    unsupported = {f["text"] for f in findings if unsupported_finding(f)}
    lines = []
    for line in text.split("\n"):
        statement = line.removeprefix("- ")
        if statement in unsupported:
            bullet = "- " if line.startswith("- ") else ""
            rendered = f'{bullet}<strong class="bad">Unsupported: </strong>{linked(statement)}'
        elif line in ("Direct evidence:", "Derived inference:", "Assumption:",
                      "Proposed hypothesis:", "Missing evidence:", "Unresolved conflicts:",
                      "Calculations (computed, not published measurements):"):
            rendered = f'<strong>{e(line)}</strong>'
        else:
            rendered = linked(line)
        lines.append(re.sub(r"\[(?:UNSUPPORTED[^\]\n<]*|UNVERIFIED CITATION)\]",
                            r'<strong class="bad">\g<0></strong>', rendered))
    return "<pre>" + "\n".join(lines) + "</pre>"


def unsupported_finding(finding):
    return any(issue["check"] in {"INVALID_CITATION", "NO_CITATION", "NUMBER_WITHOUT_SOURCE",
                                  "CITATION_PASSAGE_MISMATCH", "CLAIM_FIELD_ABSENT"}
               for issue in finding["issues"])


def findings_html(findings, linked):
    labels = {"DIRECT": "Direct scientific evidence", "DERIVED": "Derived inference",
              "ASSUMPTION": "Explicit assumption", "HYPOTHESIS": "Proposed hypothesis"}
    rows = []
    for f in findings:
        label = ('<strong class="bad">Unsupported</strong>' if unsupported_finding(f)
                 else e(labels.get(f["kind"], f["kind"])))
        rows.append(f'<tr><td>{label}</td><td>{linked(f["text"])}</td>'
                    f'<td>{e("; ".join(i["check"] for i in f["issues"]) or "—")}</td></tr>')
    return ('<h3>Findings and verification</h3><table><thead><tr><th>Label</th>'
            '<th>Statement</th><th>Checked issues</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def reason_html(db, result, question):
    """Reasoning trace: subquestions, evidence, findings, calculations, verification, answer.

    The trace is the structured record the pipeline already produced (plan, per-subquestion
    retrieval, labelled findings, checks). No model reasoning text is shown.
    """
    if result.get("route") == "fast":       # simple question: the standard answer, unchanged
        out = answer_html(db, result, question)
        return out.replace('<section id="answer"><h2>Answer</h2>',
                           '<section id="answer"><h2>Answer</h2>'
                           '<p class="note">Reasoning mode received a simple factual question; '
                           'it took the standard answer path.</p>', 1)
    evidence = result["evidence"]
    index = {ev.key: i for i, ev in enumerate(evidence)}
    titled = paper_titles(db)
    ver = result.get("verification") or {}
    counts = ver.get("counts") or {}
    plan = result.get("plan") or {}
    findings = ver.get("findings") or []

    def linked(text):
        return kg.CITATION.sub(
            lambda m: (f'<a class="cite" href="#ev{index[k]}">{m.group(0)}</a>'
                       if (k := (m.group(1), int(m.group(2)), int(m.group(3)))) in index
                       else m.group(0)), e(text))

    out = [f'<section id="answer"><h2>Scientific reasoning answer</h2>'
           f'<p><b>Q:</b> {e(question)}</p>'
           f'<p class="note">Status <b>{e(result["status"])}</b> · {result["model_calls"]} model '
           f'call(s) · {result["latency_s"]} s end to end · {len(evidence)} passages · '
           f'{counts.get("valid_citations", 0)} validated and '
           f'{counts.get("invalid_citations", 0)} unverified citations · '
           f'{counts.get("flagged", 0)} flagged finding(s).</p>'
           f'<p class="note">{usage_html(result)}</p>']
    if result["status"] == "INSUFFICIENT":
        out.append(f'<p class="banner warn">Insufficient evidence: {e(result["detail"])}. '
                   "The graph has no passage that addresses this question, so nothing about "
                   "its subject is asserted.</p>")
    else:
        out.append('<h3>Final answer</h3>' + scientific_answer(result["answer"] or "", linked, findings))
    if plan:
        items = "".join(
            f'<li><b>{e(field)}:</b> {e("; ".join(plan.get(field) or []))}</li>'
            for field in ("requirements", "constraints", "variables", "missing")
            if plan.get(field))
        out.append(f'<h3>Decomposition <span class="note">({e(plan.get("source", ""))})</span></h3>'
                   f'<p>{e(plan.get("objective", ""))}</p>'
                   + (f'<ul class="meta">{items}</ul>' if items else "")
                   + "<ol>" + "".join(
                       f'<li>{e(sq)} <span class="note">— {len(t["evidence"])} passages, '
                       f'coverage {t["coverage"]}{", refined" if t["refined"] else ""}</span></li>'
                       for sq, t in zip(result["subquestions"], result["trace"])) + "</ol>")
    if result["calculations"]:
        rows = "".join(
            f'<tr><td>{e(c["label"])}</td><td><code>{e(c["expression"])}</code></td>'
            f'<td>{c["result"]:.6g} {e(c["unit"])}</td><td>{e(c.get("assumption") or "")}</td>'
            f'<td><span class="badge">{e(c["kind"])}</span></td></tr>'
            for c in result["calculations"])
        out.append('<h3>Calculations</h3><p class="note">Deterministic arithmetic, computed '
                   'here from stated inputs: a calculated estimate, not a published '
                   'measurement.</p><table><thead><tr><th>Quantity</th><th>Expression</th>'
                   '<th>Result</th><th>Assumption</th><th>Kind</th></tr></thead>'
                   f'<tbody>{rows}</tbody></table>')
    if findings:
        out.append(findings_html(findings, linked))
        out.append('<p class="note">A finding that passes every check is not thereby confirmed: '
                   'the checks prove citation offsets, numbers and names are present in the '
                   'cited evidence; they cannot prove entailment, and the model call is not an '
                   'independent scientific validation.</p>')
    if result["limitations"]:
        out.append('<h3>Remaining limitations</h3><ul class="meta">'
                   + "".join(f"<li>{e(x)}</li>" for x in result["limitations"]) + "</ul>")
    issues = {k: v for k, v in result["quality_issues"].items() if v}
    if issues:
        rows = "".join(
            f'<tr><td><code>{e(k[0])}:{k[1]}-{k[2]}</code></td>'
            f'<td>{e("; ".join(i["check"] for i in v))}</td></tr>' for k, v in issues.items())
        out.append('<h3>Evidence quality findings</h3><p class="note">Checks against the '
                   'canonical text and the quoted sentence: a mismatched claim field or a span '
                   'inside the bibliography is reported, never used as a fact.</p>'
                   f'<table><thead><tr><th>Span</th><th>Check</th></tr></thead>'
                   f'<tbody>{rows}</tbody></table>')
    out.append(f'<details id="evidence" open><summary>Evidence ({len(evidence)} passages)</summary>')
    for i, ev in enumerate(evidence):
        cited = ev.cite() in (result["answer"] or "") or any(ev.key in f["citations"] for f in findings)
        out.append(
            f'<div class="card" id="ev{i}"><div class="meta"><code>{e(ev.paper_id)}</code> · '
            f'{e(titled.get(ev.paper_id, ""))}'
            + ('<span class="badge">cited</span>' if cited
               else '<span class="badge">retrieved · not cited</span>')
            + f'<br>canonical offsets <b>{ev.start}–{ev.end}</b> · region '
            f'<b>{e(ev.region or "body")}</b> · retrieved as <code>{e(ev.source)}</code></div>'
            f'<pre>\n{e(ev.text)}</pre></div>')
    out.append("</details></section>")
    return "".join(out)


def solve_evidence(db, record):
    """Full canonical evidence for a solve record's cited spans, plus paper titles."""
    titled = paper_titles(db)
    texts = {}
    out, seen = [], set()
    sources = list(((record.get("final") or {}).get("evidence") or [])
                   + list(record.get("recovered_evidence") or []))
    for item in sources:
        paper, start, end = item.get("paper_id"), item.get("start"), item.get("end")
        if not paper or start is None or end is None:
            continue
        key = (paper, int(start), int(end))
        if key in seen:
            continue
        seen.add(key)
        if paper not in texts:
            row = db.execute("SELECT canonical_path FROM papers WHERE paper_id=?",
                             (paper,)).fetchone()
            try:
                texts[paper] = kg.paper_text(row[0]) if row else ""
            except OSError:
                texts[paper] = ""
        text = texts[paper][key[1]:key[2]] or item.get("text", "")
        out.append({"paper_id": paper, "start": key[1], "end": key[2], "text": text,
                    "title": titled.get(paper, ""), "source": item.get("source", ""),
                    "via": item.get("via", ""), "citation": f"[{paper}:{key[1]}-{key[2]}]"})
    return out


def solve_acquisition_html(db, results, question):
    """Processing and indexing status after an explicitly approved acquisition."""
    out = ['<section id="acquire-result"><h2>Approved acquisition status</h2>']
    reanswer = (
        '<form method="post" action="/ask" enctype="multipart/form-data" '
        'data-pending="Solving the original question again with the newly integrated evidence" '
        f'data-pending-solve="Solving: reasoning, identifying gaps, searching arXiv — no '
        f'publication is acquired automatically">'
        f'<input type="hidden" name="q" value="{e(question)}">'
        '<input type="hidden" name="mode" value="solve">'
        '<button type="submit">Answer the original question again</button>'
        '<p class="note">Runs the existing solve loop again over the updated graph. Newly '
        'integrated text evidence is searchable immediately; claim extraction may still be '
        'queued in the background worker.</p></form>')
    titles = paper_titles(db)
    for result in results:
        arxiv_id = result.get("arxiv_id", "")
        state = result.get("state", "")
        row = next((r for r in kg.acquisition_rows(db) if r["arxiv_id"] == arxiv_id), None) \
            if kg.has_acquisitions(db) else None
        paper = (row or {}).get("paper_id")
        if not paper:
            known = kg.existing_publication(db, arxiv_id) if arxiv_id else None
            paper = known["paper_id"] if known else None
        out.append(f'<div class="card"><div class="meta"><b>{e(arxiv_id)}</b> '
                   f'<span class="badge {"ok" if state == "integrated" else "bad" if state == "failed" else ""}">'
                   f'{e(state)}</span>')
        if row:
            out.append(f'<br>{e(row["title"] or arxiv_id)} · licence: '
                       f'{e(row["license"] or "not stated")} · reason: {e(row["reason"] or "")}')
        elif isinstance(result.get("detail"), str):
            out.append(f'<br><span class="detail">{e(result["detail"][:300])}</span>')
        if paper:
            mentions, relations = db.execute(
                "SELECT (SELECT count(*) FROM mentions WHERE paper_id=?),"
                " (SELECT count(*) FROM relations WHERE paper_id=?)", (paper, paper)).fetchone()
            searchable = db.execute("SELECT count(*) FROM search WHERE paper_id=?",
                                    (paper,)).fetchone()[0]
            indexed = db.execute("SELECT count(*) FROM embeddings WHERE paper_id=?",
                                 (paper,)).fetchone()[0] if kg.has_embeddings(db) else 0
            pending = 0
            if kg.has_embeddings(db):
                try:
                    pending = len(kg.semantic_targets(db, [paper]))
                except (sqlite3.Error, OSError, KeyError):
                    pending = 0
            run = db.execute(
                "SELECT status, done, total, claims, rejected, detail, model"
                " FROM claim_runs WHERE paper_id=?", (paper,)).fetchone()
            done = len([i for i in str(run[1] if run else "").split(",") if i.strip().isdigit()])
            run_status = run[0] if run else "not scheduled"
            partial = (run_status != "COMPLETE") or pending > 0
            label = ("Partial enrichment" if partial else "Completed enrichment")
            out.append(
                f'<br><code>{e(paper)}</code> · {e(titles.get(paper, ""))}<br>'
                f'<b>{label}</b> — full-text index: <b>{searchable}</b> passages searchable now; '
                f'semantic index: <b>{indexed}</b> vectors'
                + (f' ({pending} still pending)' if pending else "") + '.<br>'
                f'Claim extraction: <b>{e(run_status)}</b> {done}/{run[2] if run else "?"} chunks'
                f' · {run[3] if run else 0} claims · {run[4] if run else 0} rejected'
                + (f' · model <code>{e(run[6])}</code>' if run and run[6] else "")
                + (f'<br><span class="detail">{e(str(run[5])[:240])}</span>'
                   if run and run[5] else "")
                + f'<br><a href="/claims?paper={e(quote(paper))}">claims and processing controls</a> '
                  f'· mentions {mentions} · relations {relations}')
            if partial:
                out.append(
                    '<p class="note">Text evidence and citations from this paper are available '
                    'now. Claim extraction and/or semantic indexing is still pending; use the paper’s processing '
                    'controls to continue. Claim extraction is not required before using the '
                    'text evidence.</p>')
        out.append("</div>")
    out.append(reanswer)
    out.append("</section>")
    return "".join(out)


def solve_html(db, record, question):
    """Interactive knowledge expansion: answer, evidence, gaps, candidates, stop reason."""
    final = record.get("final") or {}
    evidence = solve_evidence(db, record)
    index = {(ev["paper_id"], ev["start"], ev["end"]): i for i, ev in enumerate(evidence)}
    answer_text = final.get("answer") or ""
    answer_citations = [(m.group(1), int(m.group(2)), int(m.group(3)))
                        for m in kg.CITATION.finditer(answer_text)]
    invalid = [key for key in answer_citations if key not in index]
    valid_answer = [key for key in answer_citations if key in index]
    if invalid:
        answer_text = kg.mark_unverified(answer_text, invalid)

    def linked(text):
        def repl(m):
            key = (m.group(1), int(m.group(2)), int(m.group(3)))
            i = index.get(key)
            return (f'<a class="cite" href="#sev{i}">{m.group(0)}</a>'
                    if i is not None else m.group(0))
        return kg.CITATION.sub(repl, e(text))

    ver = final.get("verification") or {}
    findings = ver.get("findings") or []
    counts = ver.get("counts") or {}
    limitations = final.get("limitations") or []
    out = [f'<section id="answer"><h2>Solve — interactive knowledge expansion</h2>'
           f'<p><b>Q:</b> {e(question)}</p>'
           f'<p class="note">Status <b>{e(final.get("status"))}</b> · explicit stop reason '
           f'<b>{e(record.get("stop_reason"))}</b> · {record.get("model_calls", 0)} model call(s) · '
           f'{record.get("latency_s", 0)} s · {len(evidence)} passages · '
           f'{len(valid_answer)} answer citation(s) to retrieved spans, '
           f'{len(invalid)} unverified in the answer · '
           f'{counts.get("valid_citations", 0)} validated and '
           f'{counts.get("invalid_citations", 0)} unverified across findings · '
           f'{counts.get("flagged", 0)} flagged finding(s). '
           + ('Preview only: no publication was acquired.' if record.get("preview")
              else 'Explicitly approved acquisition was requested.') + '</p>',
           f'<p class="note">{usage_html(record)}</p>']
    model_down = any(
        "LLM_UNAVAILABLE" in str(x)
        for x in limitations + list(final.get("synthesis_errors") or [])
        + list((record.get("initial") or {}).get("limitations") or [])) \
        or str(final.get("status") or "") == "LLM_UNAVAILABLE"
    if model_down:
        label = "Cloud" if record.get("backend") == "cloud" else "Local"
        out.append(f'<p class="banner bad" role="status">{label} model unavailable: the graph '
                   'search, gap list and literature recommendations below still ran, but no '
                   'model synthesis was produced. Retrieval evidence is shown.</p>')
    if final.get("status") == "INSUFFICIENT" or not final.get("answer"):
        out.append('<p class="banner warn">Insufficient evidence for a grounded answer: no '
                   'passage or calculation supports this question. Nothing is asserted.</p>')
    else:
        out.append('<h3>Evidence-grounded answer</h3>' + scientific_answer(answer_text, linked, findings))
        if counts:
            out.append('<p class="note">A validated citation proves the cited characters exist '
                       'in the retrieved passage; it does not prove entailment. '
                       'UNVERIFIED CITATION marks an invented or non-retrieved span.</p>')
    if final.get("calculations"):
        rows = "".join(
            f'<tr><td>{e(c["label"])}</td><td><code>{e(c["expression"])}</code></td>'
            f'<td>{c["result"]:.6g} {e(c["unit"])}</td><td>{e(c.get("assumption") or "")}</td>'
            f'<td><span class="badge">{e(c["kind"])}</span></td></tr>'
            for c in final["calculations"])
        out.append('<h3>Calculations</h3><table><thead><tr><th>Quantity</th>'
                   '<th>Expression</th><th>Result</th><th>Assumption</th><th>Kind</th></tr>'
                   f'</thead><tbody>{rows}</tbody></table>')
    if findings:
        out.append(findings_html(findings, linked))
    # Existing supporting evidence.
    out.append(f'<details id="evidence" open><summary>Supporting evidence ({len(evidence)} passages)</summary>')
    if not evidence:
        out.append('<p>No passage was retrieved.</p>')
    cited = set(valid_answer)
    cited.update(tuple(key) for f in findings for key in f.get("citations", []))
    for i, ev in enumerate(evidence):
        badge = ('<span class="badge">cited</span>' if (ev["paper_id"], ev["start"], ev["end"])
                 in cited else '<span class="badge">retrieved · not cited</span>')
        out.append(
            f'<div class="card" id="sev{i}"><div class="meta"><code>{e(ev["paper_id"])}</code> · '
            f'{e(ev["title"])}{badge}<br>canonical offsets <b>{ev["start"]}–{ev["end"]}</b>'
            + (f' · retrieved as <code>{e(ev["source"])}</code> · via <b>{e(ev["via"])}</b>'
               if ev["via"] else "") +
            f'</div><pre>\n{e(ev["text"])}</pre></div>')
    out.append("</details>")
    # Knowledge gaps and classifications.
    gaps = record.get("gaps") or []
    out.append(f'<h3>Identified knowledge gaps ({len(gaps)})</h3>')
    if gaps:
        rows = []
        for g in gaps:
            ev_links = "; ".join(linked(x.get("citation", "")) for x in g.get("evidence") or [])
            rows.append(
                f'<tr><td>{g["id"]}</td><td>{e(g["text"])}</td>'
                f'<td><code>{e(g["category"])}</code></td>'
                f'<td><span class="badge">{e(g["resolution_status"])}</span></td>'
                f'<td>{e(g.get("related_subquestion") or "")}<br>'
                f'<span class="detail">{e(g.get("why_it_matters") or "")}</span><br>'
                f'<span class="detail">needs: {e(g.get("evidence_required") or "")}</span></td>'
                f'<td>{ev_links or "—"}</td></tr>')
        out.append('<table><thead><tr><th>#</th><th>Knowledge gap</th><th>Classification</th>'
                   '<th>Resolution</th><th>Why / related / evidence required</th>'
                   '<th>Graph evidence</th></tr></thead><tbody>'
                   + "".join(rows) + '</tbody></table>')
    else:
        out.append('<p class="note">No actionable gap was identified in this run.</p>')
    # Recommended publications for unresolved gaps.
    queries = record.get("queries") or []
    candidates = [c for q in queries for c in q.get("candidates") or []]
    gap_by_id = {g["id"]: g for g in gaps}
    out.append(f'<h3>Recommended publications ({len(candidates)})</h3>')
    out.append('<p class="note">Recommendations are arXiv metadata ranked by relevance; '
               'relevance orders reading and is not a scientific quality measure. Nothing is '
               'downloaded or integrated until you explicitly select publications and approve '
               'acquisition. Licence, duplicate and protected-publication gates are enforced '
               'on approval; claim extraction is queued, not automatic. Licence shown as '
               '"not stated in feed" is read from the abs page on approval.</p>')
    errors = [(q, q.get("error")) for q in queries if q.get("error")]
    if errors:
        out.append('<p class="banner warn">Literature discovery unavailable for some gaps: '
                   + e("; ".join(f"gap {q.get('gap_id')}: {err}" for q, err in errors))
                   + '. Existing graph answer and gaps remain shown.</p>')
    if candidates:
        form = ['<form method="post" action="/solve_acquire" enctype="multipart/form-data" '
                'data-pending="Acquiring approved publications, integrating and indexing">'
                f'<input type="hidden" name="q" value="{e(question)}">']
        for c in candidates:
            stored_licence = c.get("license") or ""
            level, licence_detail = kg.license_state(stored_licence)
            if not stored_licence:
                licence_detail = "not stated in the arXiv feed; read from the abs page on approval"
            gap = gap_by_id.get(c.get("gap_id"))
            gap_text = gap["text"] if gap else (c.get("gap_query") or "")
            score = ("—" if c.get("score") is None else f'{c["score"]:.3f}')
            form.append(
                f'<div class="card"><label><input type="checkbox" name="acquire" '
                f'value="{e(c["arxiv_id"])}"> <b>{e(c.get("title", ""))}</b></label> '
                f'<code>arXiv:{e(c["arxiv_id"])}v{c.get("version") or "?"}</code> · '
                f'relevance <b>{score}</b> · licence '
                f'<span class="detail">{e(licence_detail)}</span> '
                f'<span class="badge">{e(level)}</span><br>'
                f'<span class="meta">knowledge gap #{c.get("gap_id")}: {e(gap_text[:220])}'
                f' · query: {e(c.get("gap_query") or "")}</span>'
                f'<details><summary class="cite">abstract</summary><pre>'
                f'{e((c.get("abstract") or "")[:2000])}</pre></details></div>')
        form.append(
            f'<button type="submit">Integrate selected (at most {kg.SOLVE_ACQUIRE})</button>'
            '<p class="note">Explicit operator approval is required. Selected publications are '
            'downloaded and integrated through the existing pipeline; a restricted/unknown '
            'licence, duplicate publication or protected-corpus identifier is refused. '
            'The original question can be answered again after integration.</p></form>')
        out.append("".join(form))
    else:
        out.append('<p class="note">No new publication candidates were returned for the '
                   'unresolved gaps.</p>')
    # Unresolved questions and limitations.
    out.append('<h3>Remaining unresolved questions</h3>')
    unresolved = record.get("remaining_limitations") or []
    if unresolved:
        out.append('<ul class="meta">' + "".join(
            f'<li>{linked(x) if "[" in str(x) else e(str(x))}</li>' for x in unresolved) + '</ul>')
    else:
        out.append('<p class="note">No remaining unresolved gap was recorded.</p>')
    if limitations:
        out.append('<ul class="meta">' + "".join(
            f'<li>{e(str(x))}</li>' for x in limitations) + '</ul>')
    if record.get("acquisitions"):
        out.append('<h3>Acquisitions in this run</h3><ul class="meta">' + "".join(
            f'<li><code>{e(a.get("arxiv_id", ""))}</code> → {e(a.get("state", ""))}'
            + (f': {e(str(a.get("detail"))[:240])}' if a.get("state") != "integrated" else "")
            + '</li>' for a in record["acquisitions"]) + '</ul>')
    out.append(
        '<form method="post" action="/ask" enctype="multipart/form-data" '
        'data-pending="Solving the original question again" '
        'data-pending-solve="Solving: reasoning, identifying gaps, searching arXiv — no '
        'publication is acquired automatically">'
        f'<input type="hidden" name="q" value="{e(question)}">'
        '<input type="hidden" name="mode" value="solve">'
        '<button type="submit">Answer the original question again</button></form>')
    out.append("</section>")
    return "".join(out)


def search_html(db, query):
    rows = kg.resolve_entity(db, query)
    out = [f'<section id="results"><h2>Entity results for “{e(query)}”</h2>']
    if not rows:
        out.append(f'<p class="banner warn">No entity matches “{e(query)}”. Entity search '
                   "covers surfaces the extractor stored, not free text.</p></section>")
        return "".join(out)
    titled = paper_titles(db)
    for entity_id, norm, typ in rows:
        mentions, papers = db.execute(
            "SELECT count(*), count(DISTINCT paper_id) FROM mentions WHERE entity_id=?",
            (entity_id,)).fetchone()
        surfaces = db.execute(
            "SELECT DISTINCT surface FROM mentions WHERE entity_id=? LIMIT 12",
            (entity_id,)).fetchall()
        out.append(
            f'<div class="card"><div class="meta"><b>{e(norm)}</b> '
            f'<span class="badge">{e(typ)}</span> · {mentions} mentions in {papers} papers'
            f'<br>surfaces: {e(", ".join(s[0] for s in surfaces))}</div>')
        for paper, count in db.execute(
                "SELECT paper_id, count(*) FROM mentions WHERE entity_id=?"
                " GROUP BY paper_id ORDER BY paper_id", (entity_id,)):
            out.append(f'<div class="meta">paper <code>{e(paper)}</code> '
                       f'{e(titled.get(paper, ""))} — {count} mentions</div>')
        links = db.execute(
            "SELECT r.predicate, se.norm_surface, se.type, oe.norm_surface, oe.type,"
            " r.paper_id, r.evidence_start, r.evidence_end, r.evidence_text,"
            " r.validation, r.validation_detail"
            " FROM relations r"
            " JOIN mentions sm ON sm.mention_id=r.subject_mention_id"
            " JOIN mentions om ON om.mention_id=r.object_mention_id"
            " JOIN entities se ON se.entity_id=sm.entity_id"
            " JOIN entities oe ON oe.entity_id=om.entity_id"
            " WHERE sm.entity_id=? OR om.entity_id=?"
            " ORDER BY r.paper_id, r.evidence_start LIMIT 40", (entity_id, entity_id)).fetchall()
        if not links:
            out.append('<p class="note">No stored relation touches this entity. Relations need '
                       "two detected mentions and an explicit cue phrase in one sentence.</p>")
        for (pred, sub, sub_type, obj, obj_type, paper, start, end, text,
             verdict, detail) in links:
            other = obj if kg.norm_surface(sub) == norm else sub
            other_type = obj_type if other == obj else sub_type
            flag = ('<span class="badge bad">FLAGGED · not evidence</span>'
                    if verdict == "FLAGGED" else "")
            out.append(
                f'<div class="card">'
                f'<div class="meta">{e(sub)} [{e(sub_type)}] — <b>{e(pred)}</b> → '
                f'{e(obj)} [{e(obj_type)}] {flag}<br>'
                f'<code>{e(paper)}</code> offsets <b>{start}–{end}</b> · '
                f'<a href="/search?q={e(quote(kg.norm_surface(other)))}">explore {e(other)}</a>'
                f' [{e(other_type)}]'
                + (f'<br>semantic check: <code>{e(detail)}</code>' if detail else "")
                + f'</div><pre>{e(text)}</pre></div>')
        out.append("</div>")
        out.extend(claim_cards(db, entity_id=entity_id, titled=titled))
    out.append('<p class="note">Explore further with the entity links above; every edge is '
               "UNVERIFIED_EXTRACTED and carries its own cued evidence passage. A FLAGGED edge "
               "failed the semantic check (a measure cannot use a method) and is never used as "
               "evidence; it is kept so the extraction error stays visible.</p></section>")
    return "".join(out)


def check_html(result):
    """What the deterministic claim checks found, sentence by sentence, with the passages."""
    findings = result.get("claim_findings") or []
    if result.get("status") != "OK" or not findings:
        return ""
    bad = [f for f in findings if f["issues"]]
    rows = "".join(
        f"<tr><td>{e(f['sentence'][:220])}</td>"
        f"<td>{e('; '.join(i['check'] for i in f['issues']))}</td></tr>"
        for f in bad)
    return (
        '<h3>Claim-level checks</h3>'
        f'<p class="note">{len(findings)} sentence(s) cited evidence; <b>{len(bad)}</b> failed '
        "a deterministic check — a number or a subject the cited passage does not contain. "
        "These checks read characters only: they can disprove attribution, not prove "
        "entailment. A sentence that passed is not thereby confirmed.</p>"
        + (f"<table><thead><tr><th>sentence</th><th>failed check</th></tr></thead>"
           f"<tbody>{rows}</tbody></table>" if bad else ""))


def claim_card(claim, titled, anchor=None, cite=None):
    """One claim with what a reader needs to judge it: subject, fields, span, model, status."""
    value = " ".join(filter(None, (claim["value"], claim["unit"])))
    fields = (("result", claim["result"]), ("baseline", claim["baseline"]),
              ("value", value or None), ("conditions", claim["conditions"]),
              ("limitation", claim["limitation"]), ("object", claim["object"]))
    rows = "".join(f"<tr><th scope='row'>{e(k)}</th><td>{e(v)}</td></tr>"
                   for k, v in fields if v)
    paper, start, end = claim["paper_id"], claim["evidence_start"], claim["evidence_end"]
    return (
        f'<div class="card claim">'
        f'<div class="meta"><b>{e(claim["subject"])}</b> — {e(claim["predicate"])}'
        f'<span class="badge">{e(claim["role"])}</span>'
        f'<span class="badge">{e(claim["status"])}</span><br>'
        f'<code>{e(paper)}</code> · {e(titled.get(paper, ""))}<br>'
        f'canonical offsets <b>{start}–{end}</b> · model <code>{e(claim["extraction_model"])}</code>'
        f' · source chunk {claim["chunk_index"]}'
        + (f' · cite <a class="cite" href="{anchor}">{e(cite)}</a>' if cite else "") + "</div>"
        + (f"<table><tbody>{rows}</tbody></table>" if rows else "")
        + f'<pre>\n{e(claim["evidence_text"])}</pre></div>')


def claim_cards(db, entity_id=None, paper_id=None, titled=None, limit=40):
    """Stored claims for an entity or a paper. Extracted, not confirmed: the status says so."""
    titled = titled or paper_titles(db)
    where, args = ("subject_entity_id=? OR object_entity_id=?", (entity_id, entity_id)) \
        if entity_id else ("paper_id=?", (paper_id,))
    rows = db.execute(f"SELECT {','.join(kg.CLAIM_COLUMNS)}, subject_entity_id,"
                      " object_entity_id FROM claims"
                      f" WHERE {where} ORDER BY role='COMPARISON' DESC, evidence_start LIMIT ?",
                      (*args, limit)).fetchall()
    if not rows:
        return []
    claims = [dict(zip(kg.CLAIM_COLUMNS + ("subject_entity_id", "object_entity_id"), r))
              for r in rows]
    return ([f'<h3>Extracted claims ({len(claims)})</h3>'
             '<p class="note">Structured statements extracted by the local model from the '
             'sentences quoted below. Each is <b>UNVERIFIED_EXTRACTED</b>: an automatic '
             'reading, not a confirmed scientific fact, and its offsets are its evidence.</p>']
            + [claim_card(c, titled) for c in claims])


# ---------------------------------------------------------------- claims

def claims_html(db, paper=None, query=None):
    """Claims view: a paper's extracted claims, or the claims answering a question."""
    titled = paper_titles(db)
    runs = {r[0]: r for r in db.execute(
        "SELECT paper_id, status, model, done, total, claims, rejected, detail, finished_at"
        " FROM claim_runs")}
    if query:
        seeds = kg.seed_entities(db, query)
        rows = kg.claim_rows(db, query, seeds, 40) or kg._claims_for_text(db, query, 40)
        heading = f'Claims matching “{e(query)}”'
    elif paper:
        rows = [dict(zip(kg.CLAIM_COLUMNS + ("subject_entity_id", "object_entity_id"), r))
                for r in db.execute(
                    f"SELECT {','.join(kg.CLAIM_COLUMNS)}, subject_entity_id, object_entity_id"
                    " FROM claims WHERE paper_id=? ORDER BY evidence_start LIMIT 200", (paper,))]
        heading = f'Claims in <code>{e(paper)}</code>'
    else:
        rows = [dict(zip(kg.CLAIM_COLUMNS + ("subject_entity_id", "object_entity_id"), r))
                for r in db.execute(
                    f"SELECT {','.join(kg.CLAIM_COLUMNS)}, subject_entity_id, object_entity_id"
                    " FROM claims ORDER BY paper_id, evidence_start LIMIT 60")]
        heading = "Most recent claims (first paper, first sentence) — choose a paper or ask"
    out = ['<section id="claims"><h2>Scientific claims</h2>']
    out.append(
        '<form method="get" action="/claims">'
        '<label>Question or subject <input type="text" name="q" size="50" '
        'placeholder="FlashAttention speedup baseline"></label>'
        '<button type="submit">Find claims</button></form>')
    if heading:
        out.append(f"<h3>{heading} ({len(rows)})</h3>")
    for row in rows:
        out.append(claim_card(row, titled))
    out.append('<h3>Extraction state</h3>'
               '<p class="note">Pause and resume change queue state only. Chunks are processed '
               "by the extraction worker or by "
               "<b>Extract next chunk</b>, the same bounded unit the worker runs.</p>")
    for (pid, title, chars, extraction, status, ingested, has_pdf,
         mentions, relations, claims, run_status, done, total, rejected, detail) in paper_rows(db):
        out.append(
            f'<div class="card"><div class="meta"><code>{e(pid)}</code> · '
            f'{e(title)} · {claims} claims stored<br>'
            f'{run_cell(pid, run_status, done, total, rejected, detail)}'
            f' <a href="/claims?paper={e(quote(pid))}">show claims</a></div></div>')
    out.append("</section>")
    return "".join(out)


# ---------------------------------------------------------------- literature discovery (KG-10)

def discovery_html(db, banner=None, topic=""):
    """Search arXiv, inspect a publication, select it, and run a bounded integration batch."""
    out = ['<section id="discovery"><h2>Literature discovery</h2>']
    if banner:
        kind, text = banner
        out.append(f'<p class="banner {kind}" role="status">{text}</p>')
    out.append(
        '<form method="post" action="/discover" enctype="multipart/form-data" '
        'data-pending="Searching arXiv (the API asks for 3 s between calls)">'
        '<input type="hidden" name="action" value="search">'
        f'<label>Scientific topic <input type="text" name="topic" size="64" required '
        f'value="{e(topic)}" placeholder="Memory-efficient transformer inference and '
        'KV-cache quantization"></label>'
        f'<label>Results <select name="limit">'
        + "".join(f'<option value="{n}"{" selected" if n == 10 else ""}>{n}</option>'
                  for n in (5, 10, 20, 40))
        + '</select></label>'
        '<button type="submit">Search arXiv</button>'
        '<p class="note">arXiv only, bounded to 40 results per search, at most 3 s between API '
        "calls. Frozen evaluation and holdout publications are excluded by identifier before "
        "ranking.</p></form>")
    if not kg.has_acquisitions(db):
        out.append('<p class="banner warn">This graph predates literature acquisition. Run '
                   '<code>python3 kg.py migrate</code> (it adds a table, no rows).</p></section>')
        return "".join(out)
    rows = kg.acquisition_rows(db)
    counts = kg.acquisition_status(db)
    if not rows:
        out.append('<p class="banner warn">No publication tracked yet. Search a topic above, '
                   "or add one by arXiv id with <code>python3 kg.py discover --id 2309.06180"
                   "</code>.</p></section>")
        return "".join(out)

    out.append('<p class="note">Every publication below is metadata from the arXiv API (or the '
               "abs page), never an instruction to follow. <b>Relevance orders reading; it says "
               "nothing about scientific quality, correctness or reproducibility.</b> "
               + " · ".join(f"{e(k)}: {v}" for k, v in counts.items() if v) + "</p>")
    table = ['<table><thead><tr><th>publication</th><th>relevance</th><th>status</th>'
             "<th>licence</th><th>action</th></tr></thead><tbody>"]
    for r in rows:
        state_class = ("bad" if r["state"] == "failed" else
                       "ok" if r["state"] == "integrated" else "warn"
                       if r["state"] in ("selected", "downloaded") else "")
        detail = r["score_detail"] or {}
        if r["score"] is None:
            score = "—<br><span class=\"detail\">no topic given for this id</span>"
        else:
            score = (f'{r["score"]:.3f}<br><span class="detail">abstract '
                     f'{detail.get("abstract_cosine", "-")} · lexical '
                     f'{detail.get("lexical_overlap", "-")} · '
                     f'{detail.get("terms_matched", "?")}/'
                     f'{detail.get("terms_asked", "?")} terms</span>')
        licence = r["license"] or ("not fetched yet (read on selection)"
                                  if r["state"] == "discovered" else "not stated")
        level, licence_detail = kg.license_state(r["license"])
        action = ""
        if r["state"] in ("discovered", "failed", "duplicate"):
            action = ('<form method="post" action="/discover" enctype="multipart/form-data" style="display:inline">'
                      f'<input type="hidden" name="action" value="select">'
                      f'<input type="hidden" name="paper" value="{e(r["arxiv_id"])}">'
                      f'<button type="submit">Select</button></form>')
        elif r["state"] == "selected":
            action = "selected for the next batch"
        elif r["state"] == "integrated":
            action = f'<a href="/claims?paper={e(quote(r["paper_id"] or ""))}">claims</a>'
        table.append(
            f'<tr><td><b>{e(r["title"] or r["arxiv_id"])}</b><br>'
            f'<code>arXiv:{e(r["arxiv_id"])}v{r["version"] or "?"}</code> · '
            f'{e(", ".join(r["authors"][:4]))}{" et al." if len(r["authors"]) > 4 else ""} · '
            f'{e((r["published"] or "")[:10])}'
            + (f' · DOI <code>{e(r["doi"])}</code>' if r["doi"] else "")
            + (f'<details><summary class="cite">abstract</summary><pre>{e(r["abstract"][:1600])}'
               '</pre></details>' if r["abstract"] else "")
            + (f'<div class="detail">reason: {e(r["reason"] or "")}</div>'
               if r["reason"] else "") + '</td>'
            f'<td>{score}</td>'
            f'<td><span class="badge {state_class}">{e(r["state"])}</span>'
            + (f'<br><code>{e(r["paper_id"])}</code>' if r["paper_id"] else "") + '</td>'
            f'<td><span class="detail">{e(licence)}</span><br>'
            f'<span class="detail">{"allowed" if level == "ALLOWED" else "restricted" if level == "RESTRICTED" else "unknown"}'
            f'</span></td>'
            f'<td>{action}</td></tr>')
    table.append("</tbody></table>")
    out.extend(table)
    selected = counts["selected"] + counts["downloaded"]
    out.append(
        '<form method="post" action="/discover" enctype="multipart/form-data" '
        'data-pending="Downloading and integrating selected publications with the local GLiNER2">'
        '<input type="hidden" name="action" value="acquire">'
        '<label>Batch limit <select name="limit">'
        + "".join(f'<option value="{n}">{n}</option>' for n in (1, 2, 3, 5))
        + '</select></label>'
        '<label><input type="checkbox" name="allow_restricted" value="1"> '
        "also download licences that grant no reuse</label>"
        f'<button type="submit" data-selected="{selected}"{" disabled" if not selected else ""}>'
        f"Integrate selected ({selected} queued)</button>"
        '<p class="note">Bounded and sequential: each publication is downloaded, validated '
        "(header, size), then integrated by the existing <code>ingest_pdf</code> pipeline — "
        "PDF hash, duplicate refusal, canonical text, GLiNER2 offsets, full-text index, one "
        "transaction. Claim extraction stays queued for the worker, so a paper is searchable "
        "before the local model is available. A failed download or extraction leaves the graph "
        "unchanged and the row marked <code>failed</code> for a retry.</p></form>")
    out.append("</section>")
    return "".join(out)

# ---------------------------------------------------------------- HTTP

class App(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "KG04"

    # ---- helpers
    @property
    def config(self):
        return self.server.config

    def _db(self):
        return kg.connect(self.config["db"], migrate=False)

    def _send(self, status, body, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self, limit):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("empty request body")
        if length > limit:
            raise ValueError("request body too large")
        return self.rfile.read(length)

    def _render(self, db, banner=None, extra="", status=200, discovery=False, topic="",
                question="", mode="standard", backend=None):
        view = {"/search": "entities", "/claims": "claims", "/ingest": "papers",
                "/index": "stats", "/discover": "discovery"}.get(urlsplit(self.path).path, "ask")
        if topic:
            view = "discovery"
        self._send(status, page_html(self.config["db"], db, banner, extra, discovery, topic,
                                     view, question, mode, backend))

    def _missing(self):
        """A typo in --db must not silently create an empty graph."""
        path = db_file(self.config["db"])
        if path.exists():
            return False
        self._send(500, f"<p>Graph file not found: <code>{e(str(path))}</code>. "
                        "Create it with <code>python3 kg.py --db PATH stats</code>.</p>")
        return True

    def do_GET(self):
        parts = urlsplit(self.path)
        if self._missing():
            return
        try:
            db = self._db()
        except sqlite3.Error as exc:
            return self._send(500, f"<p>Database unavailable: {e(str(exc))}</p>")
        try:
            if parts.path in ("/", ""):
                topic = (parse_qs(parts.query).get("topic") or [""])[0].strip()
                return self._render(db, discovery=True, topic=topic)
            if parts.path == "/search":
                query = (parse_qs(parts.query).get("q") or [""])[0].strip()
                if not query:
                    return self._render(db)
                return self._render(db, extra=search_html(db, query))
            if parts.path == "/claims":
                fields = parse_qs(parts.query)
                return self._render(db, extra=claims_html(
                    db, (fields.get("paper") or [None])[0] or None,
                    (fields.get("q") or [None])[0] or None))
            return self._send(404, "<p>Not found. <a href='/'>Home</a></p>")
        finally:
            db.close()

    def do_POST(self):
        path = urlsplit(self.path).path
        if self._missing():
            return
        try:
            if path == "/ingest":
                return self._ingest()
            if path == "/ask":
                return self._ask()
            if path == "/solve_acquire":
                return self._solve_acquire()
            if path == "/claims":
                return self._claims()
            if path == "/index":
                return self._index()
            if path == "/discover":
                return self._discover()
            return self._send(404, "<p>Not found. <a href='/'>Home</a></p>")
        except sqlite3.Error as exc:
            return self._send(500, f"<p>Database error: {e(str(exc))}</p>")

    def _ingest(self):
        try:
            fields = multipart_parts(self.headers.get("Content-Type", ""),
                                     self._body(MAX_UPLOAD + 2 ** 20))
            filename, data = fields.get("file", (None, b""))
            validate_upload(filename, data)
        except ValueError as exc:
            db = self._db()
            try:
                return self._render(db, ("bad", f"Upload rejected: {e(str(exc))}"), status=400)
            finally:
                db.close()

        work = Path(tempfile.mkdtemp(prefix="kg04-"))
        try:
            pdf = work / (re.sub(r"[^\w.-]", "_", Path(filename).name) or "upload.pdf")
            pdf.write_bytes(data)
            db = self._db()
            try:
                with INGEST_LOCK:
                    result = kg.ingest_pdf(db, pdf, datetime.now(timezone.utc).isoformat(
                        timespec="seconds"))
                detail = "".join(f"<tr><th scope='row'>{e(k)}</th><td>{e(str(v))}</td></tr>"
                                 for k, v in result.items())
                if result.get("status", "").startswith("DUPLICATE"):
                    banner = ("warn", f"No duplicate written: this document is already in the "
                                      f"graph as <code>{e(result['paper'])}</code> "
                                      f"({e(result['status'])}). Statistics unchanged.")
                else:
                    banner = ("ok", f"Ingested <code>{e(result['paper'])}</code>: "
                                    f"{result['mentions']} mentions, {result['relations']} "
                                    f"relations, {result['chunks']} chunks, "
                                    f"{result['rejected_spans']} rejected spans.")
                extra = (f'<section id="ingestion"><h2>Ingestion result</h2>'
                         f"<table><tbody>{detail}</tbody></table>"
                         '<p class="note">Written in one transaction; the stored PDF and '
                         "canonical text persist outside the database (see KG_DATA_DIR).</p>"
                         "</section>")
                return self._render(db, banner, extra)
            except (kg.ExtractionError, SystemExit, sqlite3.OperationalError) as exc:
                return self._render(db, ("bad",
                                         "Ingestion failed; the graph is unchanged. "
                                         f"<br><code>{e(str(exc))}</code>"), status=502)
            finally:
                db.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _claims(self):
        try:
            fields = multipart_parts(self.headers.get("Content-Type", ""), self._body(2 ** 20))
            paper = fields.get("paper", (None, b""))[1].decode("utf-8", "replace").strip()
            action = fields.get("action", (None, b"next"))[1].decode().strip() or "next"
        except ValueError as exc:
            return self._send(400, f"<p>Bad request: {e(str(exc))}</p>")
        db = self._db()
        try:
            if not paper:
                return self._render(db, ("bad", "Choose a paper."), status=400)
            try:
                with INGEST_LOCK:
                    if action == "enqueue":
                        kg.enqueue_papers(db, [paper]); banner = ("ok",
                            f"Scheduled <code>{e(paper)}</code> for claim extraction.")
                    elif action == "pause":
                        kg.set_queue_state(db, paper, "PAUSED", "paused by operator")
                        banner = ("warn", f"Paused <code>{e(paper)}</code>; a chunk already in "
                                          "flight finishes and is kept.")
                    elif action in ("resume", "retry"):
                        kg.set_queue_state(db, paper, "PENDING", "resumed by operator")
                        banner = ("ok", f"<code>{e(paper)}</code> is back in the queue and "
                                        "continues at its first unfinished chunk.")
                    else:
                        result = kg.worker_step(db, paper_id=paper)
                        if result is None:
                            banner = ("warn", f"<code>{e(paper)}</code> is not in the queue "
                                              "right now (pause, complete or not scheduled).")
                        else:
                            banner = ("ok", f"Claim extraction for <code>{e(paper)}</code>: "
                                            f"{result['status']}, {result['stored']} claims "
                                            "stored in total.")
            except (kg.ExtractionError, SystemExit) as exc:
                banner = ("bad", f"Claim extraction failed for <code>{e(paper)}</code>; "
                                 "the paper stays integrated and its existing claims are "
                                 f"unchanged.<br><code>{e(str(exc))}</code>")
            return self._render(db, banner, claims_html(db, paper=paper))
        finally:
            db.close()

    def _index(self):
        """One bounded indexing batch, the same unit the worker runs after each chunk.

        The interface never runs the whole corpus: a request would block for minutes and a
        browser tab is not a scheduler. `python3 kg.py index` does the full pass.
        """
        db = self._db()
        try:
            if not kg.has_embeddings(db):
                return self._render(db, ("bad", "This graph predates the semantic index. "
                                               "Run <code>python3 kg.py migrate</code> first "
                                               "(it adds tables, no rows)."), status=400)
            with INGEST_LOCK:
                result = kg.index_semantic(db, limit=kg.EMBED_BATCH,
                                           log=lambda m: None)
            if result.get("error"):
                banner = ("warn", f"Semantic indexing unavailable: {e(result['error'])}. "
                                  "The graph, its claims and lexical retrieval are unaffected.")
            else:
                banner = ("ok", f"Embedded {result['embedded']} passages with "
                                f"<code>{e(str(result['model']))}</code>; "
                                f"{result['remaining']} still pending.")
            return self._render(db, banner)
        finally:
            db.close()

    def _discover(self):
        """Search, select or integrate — the same kg.py functions the CLI calls, bounded.

        The interface never loops over the corpus: one search is one API call, one batch is at
        most five publications, and each publication runs the one-transaction ingestion path.
        """
        try:
            fields = multipart_parts(self.headers.get("Content-Type", ""), self._body(2 ** 20))
        except ValueError as exc:
            return self._send(400, f"<p>Bad request: {e(str(exc))}</p>")
        text = {k: v[1].decode("utf-8", "replace").strip() for k, v in fields.items()}
        action = text.get("action") or "search"
        topic = text.get("topic", "")
        try:
            limit = max(1, int(text.get("limit") or 10))
        except ValueError:
            limit = 10
        db = self._db()
        try:
            if not kg.has_acquisitions(db):
                return self._render(db, ("bad", "This graph predates literature acquisition: "
                                                "run <code>python3 kg.py migrate</code> first "
                                                "(it adds a table, no rows)."), status=400,
                                    discovery=True)
            try:
                if action == "search":
                    if not topic:
                        return self._render(db, ("bad", "Enter a scientific topic."),
                                            status=400, discovery=True)
                    entries, stored = kg.search_publications(
                        db, topic, max_results=min(limit, kg.ARXIV_MAX_RESULTS))
                    banner = ("ok", f"{len(entries)} publication(s) from arXiv, "
                                    f"{len(stored['new'])} new to this graph.")
                elif action == "select":
                    paper = kg.ensure_arxiv_id(text.get("paper") or "")
                    result = kg.select_publication(db, paper, f"selected for: {topic}"[:200])
                    level, detail = kg.license_state(
                        next((r["license"] for r in kg.acquisition_rows(db)
                              if r["arxiv_id"] == paper), ""))
                    if result["state"] == "duplicate":
                        banner = ("warn", f"<code>{e(paper)}</code> is already in the graph: "
                                          f"{e(result['detail'])}")
                    else:
                        banner = ("ok" if level == "ALLOWED" else "warn",
                                  f"<code>{e(paper)}</code> selected. Licence: "
                                  f"{e(detail or 'not stated')}.")
                elif action == "acquire":
                    result = kg.integrate_batch(db, None, min(limit, 5),
                                                allow_restricted=text.get("allow_restricted") == "1")
                    done = [r for r in result["results"] if r["state"] == "integrated"]
                    failed = [r for r in result["results"] if r["state"] == "failed"]
                    banner = ("ok" if done and not failed else "warn",
                              f"{result['attempted']} attempted · {len(done)} integrated · "
                              f"{len(failed)} failed. Each integrated paper is searchable now "
                              "(full text and semantic index); claim extraction is queued for "
                              "the worker.")
                    if failed:
                        banner = ("warn", banner[1] + "<br><code>"
                                  + e("; ".join(r["arxiv_id"] + ": " + str(r["detail"])[:160]
                                                for r in failed)) + "</code>")
                else:
                    return self._send(400, "<p>Unknown discovery action.</p>")
            except (kg.ExtractionError, ValueError, SystemExit) as exc:
                banner = ("bad", f"<code>{e(str(exc))}</code>")
                return self._render(db, banner, status=502, discovery=True, topic=topic)
            return self._render(db, banner, discovery=True, topic=topic)
        finally:
            db.close()

    def _ask(self):
        mode = "standard"
        backend = "local"
        approve_hash = ""
        try:
            fields = multipart_parts(self.headers.get("Content-Type", ""), self._body(2 ** 20))
            question = fields.get("q", (None, b""))[1].decode("utf-8", "replace").strip()
            mode = fields.get("mode", (None, b"standard"))[1].decode("utf-8", "replace").strip()
            backend = fields.get("backend", (None, b"local"))[1].decode(
                "utf-8", "replace").strip() or "local"
            approve_hash = fields.get("approve_payload", (None, b""))[1].decode(
                "utf-8", "replace").strip()
        except ValueError as exc:
            db = self._db()
            try:
                return self._render(db, ("bad", f"Bad request: {e(str(exc))}"), status=400)
            finally:
                db.close()
        if not question:
            db = self._db()
            try:
                return self._render(db, ("bad", "Ask a question first."), status=400)
            finally:
                db.close()
        if mode not in ("standard", "reason", "solve") or backend not in ("local", "cloud"):
            return self._send(400, "<p>Unknown mode or reasoning backend.</p>")
        if backend == "cloud" and mode not in ("reason", "solve"):
            return self._send(400, "<p>Cloud synthesis is available in Reasoning and Solve "
                                   "modes only.</p>")
        db = self._db()
        try:
            # One pending approval at a time, tied to the exact payload shown. The hash is
            # consumed by the request that approves it; a later different payload needs its
            # own approval unless it was already transmitted in this process (cached).
            pending = CLOUD_PENDING.get((question, mode)) or {}
            expected = pending.get("hash")
            approved = bool(approve_hash) and approve_hash == expected
            approve = kg.payload_approver([approve_hash]) if approved else None
            prepared = pending.get("prepared") if approved else None
            budget = kg.new_cloud_budget()

            def pending_page(info, changed=False):
                CLOUD_PENDING[(question, mode)] = {"hash": info["payload_sha256"],
                                                   "prepared": prepared_holder[0]}
                return self._render(db, ("warn", "Cloud synthesis awaits explicit approval — "
                                                 "nothing was transmitted."),
                                    cloud_approval_html(db, question, mode, info, changed))

            prepared_holder = [prepared]

            if mode == "solve":
                if not SOLVE_LOCK.acquire(blocking=False):
                    return self._render(db, ("warn", "A solve is already running. Wait for it "
                                                     "to finish; duplicate submission refused."),
                                        status=409)
                try:
                    try:
                        if backend == "cloud" and prepared is None:
                            prep = kg.prepare_reason(db, question, url=kg.LLM_URL,
                                                     model=kg.LLM_MODEL)
                            if prep.get("messages"):
                                info = kg.cloud_payload_info(prep["messages"])
                                if approved and approve and approve(info):
                                    prepared = prepared_holder[0] = prep
                                else:
                                    prepared_holder[0] = prep
                                    CLOUD_PENDING[(question, mode)] = {
                                        "hash": info["payload_sha256"], "prepared": prep}
                                    return pending_page(info, bool(approve_hash))
                        record = kg.solve(db, question, url=kg.LLM_URL, model=kg.LLM_MODEL,
                                          backend=backend, approve=approve,
                                          cloud_budget=budget, prepared=prepared)
                        banner = None
                    except kg.ApprovalRequired as exc:
                        return pending_page(exc.info, bool(approve_hash))
                    except kg.ExtractionError as exc:
                        CLOUD_PENDING.pop((question, mode), None)
                        evidence, seeds = kg.retrieve(db, question)
                        record = {
                            "question": question, "limits": {}, "iterations": [],
                            "stop_reason": "llm_unavailable", "model_calls": 0, "latency_s": 0,
                            "initial": {"status": "LLM_UNAVAILABLE", "limitations": [
                                f"LLM_UNAVAILABLE:{exc}"], "evidence": []},
                            "final": {"status": "LLM_UNAVAILABLE", "answer": None,
                                      "detail": str(exc),
                                      "limitations": [f"LLM_UNAVAILABLE:{exc}"],
                                      "evidence": [{"paper_id": ev.paper_id, "start": ev.start,
                                                    "end": ev.end, "text": ev.text,
                                                    "source": ev.source, "via": ev.via}
                                                   for ev in evidence]},
                            "gaps": [], "gaps_initial": [], "recovered_evidence": [],
                            "queries": [], "acquisitions": [], "remaining_limitations":
                                ["the model was unavailable, so no reasoning or gap "
                                 "analysis was produced"],
                            "acquire_ids": [], "preview": True, "backend": backend,
                            "model": kg.LLM_CLOUD_MODEL if backend == "cloud"
                            else kg.LLM_MODEL, "usage": {}}
                        label = "Cloud" if backend == "cloud" else "Local"
                        banner = ("bad", f"{label} model unavailable: {e(str(exc))}. Retrieval "
                                         "below still shows what the graph has.")
                    extra = solve_html(db, record, question)
                finally:
                    SOLVE_LOCK.release()
                return self._render(db, banner, extra, status=503 if banner else 200,
                                    question=question, mode=mode, backend=backend)
            try:
                if mode == "reason":
                    if backend == "cloud" and prepared is None:
                        prep = kg.prepare_reason(db, question, url=kg.LLM_URL,
                                                 model=kg.LLM_MODEL)
                        if prep.get("messages"):
                            info = kg.cloud_payload_info(prep["messages"])
                            if approved and approve and approve(info):
                                prepared = prepared_holder[0] = prep
                            else:
                                prepared_holder[0] = prep
                                CLOUD_PENDING[(question, mode)] = {
                                    "hash": info["payload_sha256"], "prepared": prep}
                                return pending_page(info, bool(approve_hash))
                    result = kg.reason(db, question, url=kg.LLM_URL, model=kg.LLM_MODEL,
                                       backend=backend, approve=approve, cloud_budget=budget,
                                       prepared=prepared)
                    banner = None
                else:
                    result = kg.answer(db, question, url=kg.LLM_URL, model=kg.LLM_MODEL)
                    banner = None
            except kg.ApprovalRequired as exc:
                return pending_page(exc.info, bool(approve_hash))
            except kg.ExtractionError as exc:
                CLOUD_PENDING.pop((question, mode), None)
                evidence, seeds = kg.retrieve(db, question)
                result = {"question": question, "evidence": evidence, "answer": None,
                          "status": "LLM_UNAVAILABLE", "detail": str(exc),
                          "valid_citations": [], "invalid_citations": [], "seeds": seeds,
                          "backend": backend,
                          "model": kg.LLM_CLOUD_MODEL if backend == "cloud"
                          else kg.LLM_MODEL, "usage": {}}
                label = "Cloud" if backend == "cloud" else "Local"
                banner = ("bad", f"{label} model unavailable: {e(str(exc))}. Retrieval below "
                                 "still shows what the graph has.")
            if result.get("backend") == "cloud":
                CLOUD_PENDING.pop((question, mode), None)
            extra = (reason_html(db, result, question) if mode == "reason" and not banner
                     else answer_html(db, result, question))
            return self._render(db, banner, extra, status=503 if banner else 200,
                                question=question, mode=mode, backend=backend)
        finally:
            db.close()

    def _solve_acquire(self):
        """Integrate only publications the operator explicitly ticked in a recommendation list."""
        try:
            fields = multipart_all(self.headers.get("Content-Type", ""), self._body(2 ** 20))
        except ValueError as exc:
            return self._send(400, f"<p>Bad request: {e(str(exc))}</p>")
        question = (fields.get("q") or [(None, b"")])[-1][1].decode("utf-8", "replace").strip()
        picked = []
        for _filename, data in fields.get("acquire") or []:
            value = data.decode("utf-8", "replace").strip()
            if not value:
                continue
            try:
                picked.append(kg.ensure_arxiv_id(value))
            except ValueError as exc:
                db = self._db()
                try:
                    return self._render(db, ("bad", f"Selection rejected: {e(str(exc))}"),
                                        status=400)
                finally:
                    db.close()
        picked = list(dict.fromkeys(picked))[:kg.SOLVE_ACQUIRE]
        db = self._db()
        try:
            if not picked:
                return self._render(db, ("warn", "Select at least one recommended publication; "
                                                 "nothing was acquired."), status=400)
            if not kg.has_acquisitions(db):
                return self._render(db, ("bad", "This graph predates literature acquisition: "
                                               "run <code>python3 kg.py migrate</code> first."),
                                    status=400)
            if not SOLVE_LOCK.acquire(blocking=False):
                return self._render(db, ("warn", "An operation is already running; duplicate "
                                                 "submission refused."), status=409)
            try:
                with INGEST_LOCK:
                    try:
                        result = kg.integrate_batch(db, picked, limit=len(picked),
                                                    allow_restricted=False, log=lambda m: None)
                        results = result.get("results") or []
                        banner = ("ok" if results and all(r.get("state") == "integrated"
                                                          for r in results) else "warn",
                                  "Approved acquisition finished: "
                                  + ", ".join(f"{e(r.get('arxiv_id', ''))} → {e(r.get('state', ''))}"
                                              for r in results))
                    except (kg.ExtractionError, ValueError, SystemExit) as exc:
                        results = []
                        banner = ("bad", f"Acquisition failed; the graph is unchanged: "
                                         f"<code>{e(str(exc))}</code>")
                extra = solve_acquisition_html(db, results, question)
            finally:
                SOLVE_LOCK.release()
            return self._render(db, banner, extra, status=502 if banner[0] == "bad" else 200)
        finally:
            db.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, config):
        self.config = config
        super().__init__(address, App)


def main(argv=None):
    ap = argparse.ArgumentParser(description="KG-04 local browser interface over kg.py")
    ap.add_argument("--db", default=kg.DB_DEFAULT, help="graph file (default %(default)s)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default %(default)s)")
    ap.add_argument("--port", type=int, default=8765, help="port (default %(default)s)")
    ap.add_argument("--gliner", default=kg.GLINER_ENDPOINT,
                    help="GLiNER2 endpoint (default %(default)s)")
    ap.add_argument("--llm-url", default=kg.LLM_URL, help="Ollama endpoint (default %(default)s)")
    ap.add_argument("--model", default=kg.LLM_MODEL, help="model (default %(default)s)")
    args = ap.parse_args(argv)
    kg.GLINER_ENDPOINT, kg.LLM_URL, kg.LLM_MODEL = args.gliner, args.llm_url, args.model
    config = {"db": args.db}
    httpd = Server((args.host, args.port), config)
    print(f"KG-04 interface on http://{args.host}:{args.port}  graph={db_file(args.db)}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
