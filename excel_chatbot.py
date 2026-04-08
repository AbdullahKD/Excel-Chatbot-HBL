"""
HBL Excel Chatbot — Two Page Version
======================================
Page 1: http://localhost:8000         → Upload your Excel file
Page 2: http://localhost:8000/chat    → Chat with your data

The key difference: chat page uses a plain HTML form submission
so it works regardless of JavaScript issues.

Dependencies:
    pip install pandas openpyxl sentence-transformers chromadb requests fastapi uvicorn python-multipart

Run:
    python3 excel_chatbot.py
"""

import os
import tempfile
import requests
import pandas as pd
import chromadb
import uvicorn

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
OLLAMA_MODEL    = "llama3:8b"
OLLAMA_URL      = "http://localhost:11434/api/generate"
EMBED_MODEL     = "all-MiniLM-L6-v2"
CHROMA_DIR      = "./chroma_excel_db"
COLLECTION_NAME = "excel_data"
TOP_K           = 6
CHUNK_ROWS      = 50

# ─────────────────────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────────────────────
embedder     = None
chroma_col   = None
chat_history = []
file_meta    = {"filename": "", "rows": 0, "cols": 0}
messages     = []   # list of {"role": "user"/"bot", "text": "..."}


# ─────────────────────────────────────────────────────────────
# CORE LOGIC
# ─────────────────────────────────────────────────────────────
def excel_to_chunks(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        sheets = {"Sheet1": pd.read_csv(filepath)}
    else:
        xl     = pd.ExcelFile(filepath)
        sheets = {n: xl.parse(n) for n in xl.sheet_names}

    chunks, main_df, cid = [], None, 0

    for sheet, df in sheets.items():
        df = df.fillna("N/A")
        if main_df is None:
            main_df = df

        lines = [f"Sheet: {sheet}", f"Rows: {len(df)} | Columns: {len(df.columns)}", "Columns:"]
        for col, dtype in df.dtypes.items():
            lines.append(f"  - {col} ({dtype})")
        chunks.append({"id": f"c{cid}", "text": "\n".join(lines), "meta": {"sheet": sheet, "type": "schema"}}); cid += 1

        num = df.select_dtypes(include="number")
        if not num.empty:
            chunks.append({"id": f"c{cid}", "text": f"Sheet: {sheet} Stats:\n{num.describe().round(4).to_string()}", "meta": {"sheet": sheet, "type": "stats"}}); cid += 1

        for col in df.select_dtypes(exclude="number").columns:
            freq  = df[col].value_counts().head(30)
            lines = [f"Sheet: {sheet} | '{col}' values:"] + [f"  {v}: {c}" for v, c in freq.items()]
            chunks.append({"id": f"c{cid}", "text": "\n".join(lines), "meta": {"sheet": sheet, "type": "freq"}}); cid += 1

        for start in range(0, len(df), CHUNK_ROWS):
            batch = df.iloc[start: start + CHUNK_ROWS]
            lines = [f"Sheet: {sheet} | Rows {start+1}-{start+len(batch)}:"]
            for _, row in batch.iterrows():
                lines.append(" | ".join(f"{c}: {v}" for c, v in row.items()))
            chunks.append({"id": f"c{cid}", "text": "\n".join(lines), "meta": {"sheet": sheet, "type": "rows"}}); cid += 1

    return main_df, chunks


def build_vector_store(chunks):
    global embedder
    if embedder is None:
        print("Loading embedding model...")
        embedder = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    col   = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    texts = [c["text"] for c in chunks]
    ids   = [c["id"]   for c in chunks]
    metas = [c["meta"] for c in chunks]

    vecs = []
    for i in range(0, len(texts), 64):
        vecs.extend(embedder.encode(texts[i:i+64], normalize_embeddings=True, show_progress_bar=False).tolist())

    col.add(ids=ids, documents=texts, embeddings=vecs, metadatas=metas)
    print(f"Vector store ready: {len(chunks)} chunks")
    return col


def retrieve(query):
    qv      = embedder.encode([query], normalize_embeddings=True).tolist()
    results = chroma_col.query(query_embeddings=qv, n_results=TOP_K, include=["documents"])
    return "\n\n---\n\n".join(results["documents"][0])


def md_to_html(text: str) -> str:
    """
    Converts basic markdown from the LLM into clean HTML.
    Handles: **bold**, *italic*, bullet points, numbered lists, line breaks.
    """
    import re
    lines   = text.split("\n")
    out     = []
    in_ul   = False
    in_ol   = False

    for line in lines:
        stripped = line.strip()

        # Close open lists if line is not a list item
        if in_ul and not stripped.startswith(("- ", "* ", "• ")):
            out.append("</ul>"); in_ul = False
        if in_ol and not re.match(r"^\d+[\.\)]\s", stripped):
            out.append("</ol>"); in_ol = False

        if not stripped:
            out.append("<br>")
            continue

        # Bullet list
        if stripped.startswith(("- ", "* ", "• ")):
            if not in_ul:
                out.append("<ul>"); in_ul = True
            content = stripped.lstrip("-*• ").strip()
            content = _inline_md(content)
            out.append(f"<li>{content}</li>")
            continue

        # Numbered list
        m = re.match(r"^(\d+)[\.\)]\s+(.*)", stripped)
        if m:
            if not in_ol:
                out.append("<ol>"); in_ol = True
            content = _inline_md(m.group(2))
            out.append(f"<li>{content}</li>")
            continue

        # Heading-like lines (e.g. **Summary:**)
        if stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4:
            inner = stripped[2:-2]
            out.append(f"<p><strong>{inner}</strong></p>")
            continue

        # Normal paragraph
        out.append(f"<p>{_inline_md(stripped)}</p>")

    if in_ul: out.append("</ul>")
    if in_ol: out.append("</ol>")

    return "\n".join(out)


def _inline_md(text: str) -> str:
    import re
    # Escape HTML first
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # **bold**
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # *italic*
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    # `code`
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def ask_ollama(question, context):
    hist = "".join(f"User: {u}\nAssistant: {b}\n" for u, b in chat_history[-4:])
    prompt = f"""You are a data analyst for HBL. Answer questions based only on the Excel data below.
If the answer is not in the data, say so clearly. Be concise and accurate.

Previous conversation:
{hist}
Excel data:
{context}

Question: {question}
Answer:"""

    try:
        r = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 4096}
        }, timeout=120)
        r.raise_for_status()
        return r.json().get("response", "Empty response.").strip()
    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Please run: ollama serve"
    except Exception as e:
        return f"Error: {str(e)}"


# ─────────────────────────────────────────────────────────────
# FASTAPI
# ─────────────────────────────────────────────────────────────
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ─────────────────────────────────────────────────────────────
# UPLOAD PAGE  →  GET /
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def upload_page():
    file_loaded = chroma_col is not None
    filename    = file_meta["filename"]
    rows        = file_meta["rows"]
    cols        = file_meta["cols"]

    ready_banner = ""
    if file_loaded:
        ready_banner = f"""
        <div class="ready-banner">
            ✅ <strong>{filename}</strong> is loaded — {rows:,} rows, {cols} columns.
            <a href="/chat">Go to Chat →</a>
        </div>"""

    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>HBL Excel Bot — Upload</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --teal:#00897B;--tl:#E0F2F1;--tm:#4DB6AC;--td:#00695C;
  --w:#fff;--off:#F7FAFA;--b:#D0ECEA;--tx:#1A2E2C;--mu:#6B8F8C;
}}
body{{font-family:'DM Sans',sans-serif;background:var(--off);color:var(--tx);min-height:100vh}}
nav{{height:58px;background:var(--w);border-bottom:1px solid var(--b);display:flex;align-items:center;padding:0 32px;gap:12px;box-shadow:0 1px 4px rgba(0,137,123,.06)}}
.logo{{width:32px;height:32px;background:var(--teal);border-radius:8px;display:flex;align-items:center;justify-content:center}}
.logo svg{{width:17px;height:17px;fill:white}}
.brand{{font-size:.95rem;font-weight:600}}
.nav-links{{margin-left:auto;display:flex;gap:4px}}
.nav-link{{padding:7px 16px;border-radius:8px;font-size:.85rem;font-weight:500;text-decoration:none;color:var(--mu);transition:all .15s}}
.nav-link:hover{{background:var(--tl);color:var(--td)}}
.nav-link.active{{background:var(--teal);color:white}}
.page{{max-width:720px;margin:48px auto;padding:0 24px}}
h1{{font-size:1.8rem;font-weight:600;margin-bottom:8px}}
.sub{{color:var(--mu);margin-bottom:32px;font-size:.95rem}}
.ready-banner{{background:#E8F5E9;border:1px solid #C8E6C9;color:#2E7D32;padding:14px 20px;border-radius:10px;margin-bottom:24px;font-size:.9rem}}
.ready-banner a{{color:var(--teal);font-weight:600;text-decoration:none;margin-left:8px}}
.card{{background:var(--w);border-radius:16px;padding:32px;box-shadow:0 4px 24px rgba(0,137,123,.08)}}
form{{display:flex;flex-direction:column;gap:20px}}
.file-label{{display:block;border:2px dashed var(--tm);border-radius:12px;padding:40px 20px;text-align:center;cursor:pointer;transition:all .2s;background:var(--tl)}}
.file-label:hover{{border-color:var(--teal);background:#C8E6E3}}
.file-label svg{{width:40px;height:40px;stroke:var(--teal);fill:none;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round;display:block;margin:0 auto 12px}}
.file-label strong{{display:block;font-size:1rem;font-weight:600;margin-bottom:4px}}
.file-label span{{font-size:.8rem;color:var(--mu)}}
input[type=file]{{display:none}}
.btn{{background:var(--teal);color:white;border:none;border-radius:10px;padding:14px;font-size:.95rem;font-weight:600;font-family:'DM Sans',sans-serif;cursor:pointer;transition:all .2s;width:100%}}
.btn:hover{{background:var(--td)}}
.note{{font-size:.78rem;color:var(--mu);text-align:center}}
</style>
</head>
<body>
<nav>
  <div class="logo"><svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 01-2 2H5a2 2 0 01-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg></div>
  <span class="brand">HBL Excel Bot</span>
  <div class="nav-links">
    <a href="/" class="nav-link active">📁 Upload</a>
    <a href="/chat" class="nav-link">💬 Chat</a>
  </div>
</nav>
<div class="page">
  <h1>Upload your Excel file</h1>
  <p class="sub">Upload a .xlsx, .xls or .csv file. Once processed, go to the Chat page to ask questions.</p>
  {ready_banner}
  <div class="card">
    <form method="post" action="/do-upload" enctype="multipart/form-data">
      <label class="file-label" for="fileInput">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        <strong>Click to select your file</strong>
        <span>Supports .xlsx, .xls, .csv</span>
      </label>
      <input type="file" id="fileInput" name="file" accept=".xlsx,.xls,.csv" required
             onchange="document.querySelector('.file-label strong').textContent = this.files[0].name"/>
      <button type="submit" class="btn">📥 Upload &amp; Process File</button>
      <p class="note">Your file is processed locally — it never leaves your machine.</p>
    </form>
  </div>
</div>
</body>
</html>""")


# ─────────────────────────────────────────────────────────────
# UPLOAD HANDLER  →  POST /do-upload
# ─────────────────────────────────────────────────────────────
@app.post("/do-upload")
async def do_upload(file: UploadFile = File(...)):
    global chroma_col, chat_history, file_meta, messages
    try:
        suffix = os.path.splitext(file.filename)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        print(f"Processing: {file.filename}")
        df, chunks   = excel_to_chunks(tmp_path)
        chroma_col   = build_vector_store(chunks)
        chat_history = []
        messages     = []
        file_meta    = {"filename": file.filename, "rows": len(df), "cols": len(df.columns)}
        os.unlink(tmp_path)

        print(f"Ready: {file.filename} — {len(df)} rows, {len(df.columns)} cols")

        # Redirect back to upload page which will show the ready banner
        return RedirectResponse(url="/", status_code=303)

    except Exception as e:
        print(f"Upload error: {e}")
        return HTMLResponse(f"<h2>Error: {e}</h2><a href='/'>Go back</a>", status_code=500)


# ─────────────────────────────────────────────────────────────
# CHAT PAGE  →  GET /chat
# ─────────────────────────────────────────────────────────────
@app.get("/chat", response_class=HTMLResponse)
async def chat_page():
    file_loaded = chroma_col is not None
    filename    = file_meta["filename"]

    # Build message history HTML
    msg_html = ""
    if not messages:
        msg_html = """
        <div class="welcome">
          <div class="w-icon">💬</div>
          <h2>HBL Excel Assistant</h2>
          <p>Ask me anything about your uploaded data.</p>
        </div>"""
    else:
        for m in messages:
            role_class = "user" if m["role"] == "user" else "bot"
            label      = "You" if m["role"] == "user" else "AI"
            if m.get("is_html"):
                text = m["text"]
            else:
                text = m["text"].replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br>")
            msg_html += f"""
            <div class="msg {role_class}">
              <div class="av {role_class}">{label}</div>
              <div class="bubble">{text}</div>
            </div>"""

    no_file_banner = ""
    if not file_loaded:
        no_file_banner = """
        <div class="warn-banner">
          ⚠️ No file loaded yet. <a href="/">Upload an Excel file first →</a>
        </div>"""

    file_badge = f'<span class="file-badge">📊 {filename}</span>' if file_loaded else ""

    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>HBL Excel Bot — Chat</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --teal:#00897B;--tl:#E0F2F1;--tm:#4DB6AC;--td:#00695C;
  --w:#fff;--off:#F7FAFA;--b:#D0ECEA;--tx:#1A2E2C;--mu:#6B8F8C;
}}
html,body{{height:100%;font-family:'DM Sans',sans-serif;background:var(--off);color:var(--tx)}}
nav{{height:58px;background:var(--w);border-bottom:1px solid var(--b);display:flex;align-items:center;padding:0 32px;gap:12px;box-shadow:0 1px 4px rgba(0,137,123,.06);flex-shrink:0}}
.logo{{width:32px;height:32px;background:var(--teal);border-radius:8px;display:flex;align-items:center;justify-content:center}}
.logo svg{{width:17px;height:17px;fill:white}}
.brand{{font-size:.95rem;font-weight:600}}
.nav-links{{margin-left:auto;display:flex;align-items:center;gap:8px}}
.nav-link{{padding:7px 16px;border-radius:8px;font-size:.85rem;font-weight:500;text-decoration:none;color:var(--mu);transition:all .15s}}
.nav-link:hover{{background:var(--tl);color:var(--td)}}
.nav-link.active{{background:var(--teal);color:white}}
.file-badge{{background:var(--tl);color:var(--td);font-size:.75rem;font-weight:500;padding:4px 12px;border-radius:20px;border:1px solid var(--b);font-family:'DM Mono',monospace}}
.warn-banner{{background:#FFF8E1;border-bottom:1px solid #FFE082;padding:10px 32px;font-size:.85rem;color:#795548;display:flex;align-items:center;gap:8px;flex-shrink:0}}
.warn-banner a{{color:var(--teal);font-weight:600;text-decoration:none}}
.shell{{display:flex;flex-direction:column;height:calc(100vh - 58px)}}
.chat-header{{background:var(--teal);padding:14px 24px;display:flex;align-items:center;gap:10px;flex-shrink:0}}
.ch-dot{{width:9px;height:9px;border-radius:50%;background:{"#A5F3C4" if file_loaded else "rgba(255,255,255,.4)"}}}
.ch-title{{color:white;font-weight:600;font-size:.9rem}}
.ch-sub{{color:rgba(255,255,255,.7);font-size:.72rem;margin-top:1px}}
.msgs{{flex:1;overflow-y:auto;padding:24px 32px;display:flex;flex-direction:column;gap:16px}}
.welcome{{display:flex;flex-direction:column;align-items:center;justify-content:center;flex:1;text-align:center;gap:12px;opacity:.6}}
.w-icon{{font-size:2.5rem}}
.welcome h2{{font-size:1.1rem;font-weight:600}}
.welcome p{{font-size:.85rem;color:var(--mu);max-width:280px;line-height:1.6}}
.msg{{display:flex;gap:10px;align-items:flex-end}}
.msg.user{{flex-direction:row-reverse}}
.av{{width:30px;height:30px;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0;font-size:.7rem;font-weight:600}}
.av.bot{{background:var(--teal);color:white}}
.av.user{{background:var(--tx);color:white}}
.bubble{{max-width:70%;padding:11px 15px;border-radius:16px;font-size:.875rem;line-height:1.6;word-break:break-word}}
.bubble p{{margin-bottom:6px}}
.bubble p:last-child{{margin-bottom:0}}
.bubble ul,.bubble ol{{margin:6px 0 6px 18px}}
.bubble li{{margin-bottom:3px}}
.bubble strong{{font-weight:600}}
.bubble br{{display:block;content:"";margin-top:4px}}
.msg.bot .bubble{{background:var(--w);border-bottom-left-radius:3px;box-shadow:0 1px 4px rgba(0,137,123,.07)}}
.msg.user .bubble{{background:var(--teal);color:white;border-bottom-right-radius:3px}}
.suggestions{{padding:0 32px 10px;display:flex;flex-wrap:wrap;gap:6px;flex-shrink:0}}
.chip{{background:var(--w);border:1px solid var(--b);border-radius:20px;padding:5px 14px;font-size:.78rem;color:var(--td);cursor:pointer;font-family:'DM Sans',sans-serif;text-decoration:none;display:inline-block;transition:all .15s}}
.chip:hover{{background:var(--tl);border-color:var(--tm)}}
.input-section{{padding:14px 32px 20px;background:var(--w);border-top:1px solid var(--b);flex-shrink:0}}
form.chat-form{{display:flex;gap:10px;align-items:flex-end}}
.ibox{{flex:1;background:var(--off);border:1.5px solid var(--b);border-radius:12px;padding:10px 14px;transition:border-color .2s}}
.ibox:focus-within{{border-color:var(--teal)}}
.ibox textarea{{width:100%;border:none;background:transparent;resize:none;font-family:'DM Sans',sans-serif;font-size:.875rem;color:var(--tx);outline:none;line-height:1.5;display:block}}
.ibox textarea::placeholder{{color:var(--mu)}}
.send-btn{{width:44px;height:44px;background:var(--teal);border:none;border-radius:10px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:background .15s}}
.send-btn:hover{{background:var(--td)}}
.send-btn svg{{width:16px;height:16px;fill:none;stroke:white;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}}
::-webkit-scrollbar{{width:4px}}
::-webkit-scrollbar-thumb{{background:var(--b);border-radius:10px}}
</style>
</head>
<body>
<nav>
  <div class="logo"><svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 01-2 2H5a2 2 0 01-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg></div>
  <span class="brand">HBL Excel Bot</span>
  <div class="nav-links">
    {file_badge}
    <a href="/" class="nav-link">📁 Upload</a>
    <a href="/chat" class="nav-link active">💬 Chat</a>
  </div>
</nav>

{no_file_banner}

<div class="shell">
  <div class="chat-header">
    <div class="ch-dot"></div>
    <div>
      <div class="ch-title">HBL Excel Assistant</div>
      <div class="ch-sub">{"Ready — " + filename if file_loaded else "Upload a file to begin"}</div>
    </div>
  </div>

  <div class="msgs" id="msgs">
    {msg_html}
  </div>

  <div class="suggestions">
    <a href="/do-ask?q=How+many+rows+are+there%3F" class="chip">How many rows?</a>
    <a href="/do-ask?q=What+are+the+column+names%3F" class="chip">Column names?</a>
    <a href="/do-ask?q=Summarise+the+data" class="chip">Summarise data</a>
    <a href="/do-ask?q=Show+numeric+statistics" class="chip">Numeric stats</a>
    <a href="/do-ask?q=What+are+the+most+common+values%3F" class="chip">Common values?</a>
  </div>

  <div class="input-section">
    <form class="chat-form" method="post" action="/do-ask">
      <div class="ibox">
        <textarea name="question" rows="1" placeholder="Ask anything about your data… (click Send or press the button)">{{}}</textarea>
      </div>
      <button type="submit" class="send-btn">
        <svg viewBox="0 0 24 24"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
      </button>
    </form>
  </div>
</div>

<script>
// Scroll to bottom of messages
var msgsEl = document.getElementById('msgs');
if (msgsEl) msgsEl.scrollTop = msgsEl.scrollHeight;
</script>
</body>
</html>""")


# ─────────────────────────────────────────────────────────────
# CHAT HANDLER  →  POST /do-ask  or  GET /do-ask?q=...
# ─────────────────────────────────────────────────────────────
@app.post("/do-ask")
async def do_ask_post(question: str = Form(...)):
    return await _handle_question(question)

@app.get("/do-ask")
async def do_ask_get(q: str = ""):
    return await _handle_question(q)

async def _handle_question(question: str):
    global chroma_col, chat_history, messages

    question = question.strip()
    if not question:
        return RedirectResponse(url="/chat", status_code=303)

    if chroma_col is None:
        messages.append({"role": "user",  "text": question})
        messages.append({"role": "bot",   "text": "⚠️ Please upload an Excel file first."})
        return RedirectResponse(url="/chat", status_code=303)

    print(f"Question: {question}")
    context     = retrieve(question)
    answer_raw  = ask_ollama(question, context)
    answer_html = md_to_html(answer_raw)
    chat_history.append((question, answer_raw))
    messages.append({"role": "user", "text": question, "is_html": False})
    messages.append({"role": "bot",  "text": answer_html, "is_html": True})
    print(f"Answer: {answer_raw[:80]}...")

    return RedirectResponse(url="/chat", status_code=303)


# ─────────────────────────────────────────────────────────────
# CLEAR CHAT
# ─────────────────────────────────────────────────────────────
@app.get("/clear")
async def clear():
    global chat_history, messages
    chat_history = []
    messages     = []
    return RedirectResponse(url="/chat", status_code=303)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  HBL Excel Chatbot")
    print("=" * 55)
    print(f"  LLM        : {OLLAMA_MODEL}")
    print(f"  Embeddings : {EMBED_MODEL}")
    print(f"  Vector DB  : ChromaDB")
    print("=" * 55)
    print("  Upload : http://localhost:8000")
    print("  Chat   : http://localhost:8000/chat")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")