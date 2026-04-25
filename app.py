"""
app.py  —  AI Chatbot
PDF Upload is on the MAIN PAGE (not sidebar) so it's always visible.
FAISS stored locally · LangChain · AI Powered
"""

import os
import sys
import streamlit as st
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# ── sys.path fix ──────────────────────────────────────────────────────────────
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import rag_pipeline
load_dotenv(dotenv_path=_APP_DIR / ".env")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",   # sidebar collapsed by default
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }

:root {
    --brand: #10A37F; --brand-light: #E6F7F2; --brand-dark: #0A7A60;
    --surface: #FFFFFF; --surface-2: #F7F9FA; --surface-3: #EDEEF3;
    --border: rgba(0,0,0,.09);
    --text: #0D0E12; --text-2: #485068; --text-3: #9097B0;
    --red: #C0392B; --red-light: #FDECEA;
    --r8: 8px; --r12: 12px; --r16: 16px; --r20: 20px; --r999: 999px;
    --sh-xs: 0 1px 3px rgba(0,0,0,.06);
    --sh-sm: 0 2px 10px rgba(0,0,0,.08);
    --sh-md: 0 4px 20px rgba(0,0,0,.10);
}

/* ── Top navigation bar ── */
.navbar {
    background: #fff;
    border-bottom: 1px solid var(--border);
    padding: 0 28px;
    height: 56px;
    display: flex; align-items: center; justify-content: space-between;
    position: sticky; top: 0; z-index: 300;
    box-shadow: var(--sh-xs);
}
.navbar-brand {
    display: flex; align-items: center; gap: 10px;
}
.navbar-icon {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg,#10A37F,#1AC8A0);
    display: flex; align-items: center; justify-content: center; font-size: 18px;
}
.navbar-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px; font-weight: 700; color: var(--text);
}
.navbar-sub { font-size: 11px; color: var(--text-3); }
.badge {
    display: inline-flex; align-items: center; gap: 5px;
    border-radius: var(--r999); padding: 4px 12px; font-size: 12px; font-weight: 500;
}
.badge-green { background: var(--brand-light); color: var(--brand-dark); }
.badge-red   { background: var(--red-light);   color: var(--red); }
.bdot { width: 6px; height: 6px; border-radius: 50%; }
.badge-green .bdot { background: var(--brand); }
.badge-red   .bdot { background: var(--red); }

/* ── Two-column layout ── */
.layout {
    display: flex; height: calc(100vh - 56px);
}

/* ── Left panel (upload + config) ── */
.left-panel {
    width: 360px; flex-shrink: 0;
    background: #fff;
    border-right: 1px solid var(--border);
    overflow-y: auto; padding: 20px;
}

/* ── Right panel (chat) ── */
.right-panel {
    flex: 1; display: flex; flex-direction: column; overflow: hidden;
    background: var(--surface-2);
}

/* ── Upload card ── */
.upload-card {
    background: linear-gradient(135deg,rgba(16,163,127,.06),rgba(16,163,127,.02));
    border: 2px dashed rgba(16,163,127,.35);
    border-radius: var(--r16); padding: 20px; margin-bottom: 16px;
    text-align: center; transition: all .2s;
}
.upload-card:hover {
    border-color: rgba(16,163,127,.7);
    background: linear-gradient(135deg,rgba(16,163,127,.1),rgba(16,163,127,.04));
}
.upload-card-icon { font-size: 32px; margin-bottom: 8px; }
.upload-card-title { font-size: 14px; font-weight: 600; color: var(--text); margin-bottom: 4px; }
.upload-card-sub { font-size: 12px; color: var(--text-3); }

/* ── Section headings inside panel ── */
.panel-section {
    font-size: 11px; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; color: var(--text-3);
    margin: 18px 0 8px;
}

/* ── Key status ── */
.key-ok  { display:flex;align-items:center;gap:6px;background:#E6F7F2;border:1px solid rgba(16,163,127,.25);border-radius:var(--r8);padding:8px 12px;font-size:12px;font-weight:500;color:#0A7A60; }
.key-err { display:flex;align-items:center;gap:6px;background:var(--red-light);border:1px solid rgba(192,57,43,.25);border-radius:var(--r8);padding:8px 12px;font-size:12px;font-weight:500;color:var(--red); }

/* ── Storage info ── */
.store-info {
    background: var(--surface-2); border: 1px solid var(--border);
    border-radius: var(--r8); padding: 10px 12px; margin-bottom: 10px;
}
.store-label { font-size:10px;font-weight:600;color:var(--text-3);letter-spacing:.5px;margin-bottom:4px; }
.store-path  { font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--text-2);word-break:break-all;line-height:1.5; }

/* ── Indexed doc cards ── */
.doc-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--r12); padding: 12px 14px; margin-bottom: 8px;
}
.doc-card-name  { font-size:13px;font-weight:600;color:var(--text);margin-bottom:3px; }
.doc-card-meta  { font-size:11px;color:var(--text-3); }
.doc-card-path  { font-size:10px;font-family:'JetBrains Mono',monospace;color:var(--brand-dark);margin-top:4px;word-break:break-all; }
.doc-card-badge { display:inline-block;background:var(--brand-light);color:var(--brand-dark);font-size:10px;font-weight:600;border-radius:4px;padding:1px 7px;margin-top:5px; }

/* ── Stat row ── */
.stat-row { display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0; }
.stat-box { background:var(--surface-2);border:1px solid var(--border);border-radius:var(--r8);padding:10px 8px;text-align:center; }
.stat-v   { font-size:20px;font-weight:700;color:var(--brand-dark);font-family:'Space Grotesk',sans-serif; }
.stat-l   { font-size:10px;color:var(--text-3);letter-spacing:.5px;margin-top:2px; }

/* ── Chat messages ── */
.chat-messages {
    flex: 1; overflow-y: auto; padding: 24px 28px;
    display: flex; flex-direction: column; gap: 20px;
}
.msg-row      { display:flex;align-items:flex-start;gap:12px; }
.msg-row.user { flex-direction:row-reverse; }
.av           { width:36px;height:36px;border-radius:10px;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:18px; }
.av-ai        { background:linear-gradient(135deg,#10A37F,#1AC8A0); }
.av-user      { background:var(--surface-3);border:1px solid var(--border); }
.bubble-col   { display:flex;flex-direction:column;max-width:72%; }
.msg-row.user .bubble-col { align-items:flex-end; }
.bubble       { padding:12px 16px;border-radius:var(--r16);font-size:14px;line-height:1.7;word-wrap:break-word; }
.bubble-ai    { background:var(--surface);border:1px solid var(--border);border-top-left-radius:4px;color:var(--text);box-shadow:var(--sh-xs); }
.bubble-user  { background:linear-gradient(135deg,#10A37F,#17B899);color:#fff;border-top-right-radius:4px;box-shadow:0 4px 14px rgba(16,163,127,.25); }
.msg-time     { font-size:11px;color:var(--text-3);margin-top:5px;padding:0 3px; }
.src-row      { display:flex;flex-wrap:wrap;gap:5px;margin-top:8px; }
.src-chip     { display:inline-flex;align-items:center;gap:4px;background:var(--brand-light);color:var(--brand-dark) !important;border:1px solid rgba(16,163,127,.2);border-radius:var(--r999);padding:2px 9px;font-size:11px;font-weight:500; }

/* ── Welcome screen ── */
.welcome {
    flex:1;display:flex;flex-direction:column;
    align-items:center;justify-content:center;
    padding:48px 24px;text-align:center;color:var(--text-3);
}
.welcome-icon { font-size:52px;margin-bottom:16px; }
.welcome-h    { font-family:'Space Grotesk',sans-serif;font-size:22px;font-weight:700;color:var(--text);margin-bottom:8px; }
.welcome-p    { font-size:14px;color:var(--text-2);max-width:360px;line-height:1.7; }

/* ── Chat input bar ── */
.input-bar {
    background: #fff; border-top: 1px solid var(--border);
    padding: 14px 20px;
}

/* Streamlit widget overrides */
.stTextInput > div > div > input {
    border-radius: var(--r12) !important;
    border: 1.5px solid var(--border) !important;
    background: var(--surface-2) !important;
    font-size: 14px !important;
    transition: border-color .18s, box-shadow .18s !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--brand) !important;
    box-shadow: 0 0 0 3px rgba(16,163,127,.14) !important;
}
div[data-testid="stForm"] {
    background: transparent !important;
    border: none !important; padding: 0 !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg,#10A37F,#17B899) !important;
    border: none !important; color: #fff !important;
    border-radius: var(--r12) !important; font-weight: 600 !important;
    box-shadow: 0 3px 10px rgba(16,163,127,.28) !important;
    transition: all .18s !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 5px 16px rgba(16,163,127,.40) !important;
}
.stButton > button {
    border-radius: var(--r8) !important;
    transition: all .18s !important;
}
.stProgress > div > div { background: linear-gradient(90deg,#10A37F,#1AC8A0) !important; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: var(--r999); }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
for _k, _v in {"messages":[], "doc_meta":{}, "chain":None, "retriever":None}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

def fmt_time(dt):
    return dt.strftime("%I:%M %p") if dt else ""

_raw_key = os.getenv("OPENAI_API_KEY", "").strip()
key_ok   = bool(_raw_key) and "placeholder" not in _raw_key

# Rebuild chain on reload if index exists
if bool(st.session_state.doc_meta) and key_ok and st.session_state.chain is None:
    try:
        chain, ret = rag_pipeline.build_rag_chain()
        st.session_state.chain     = chain
        st.session_state.retriever = ret
    except Exception:
        pass

ready     = bool(st.session_state.doc_meta) and key_ok
doc_count = len(st.session_state.doc_meta)


# ══════════════════════════════════════════════════════════════════════════════
# NAVBAR
# ══════════════════════════════════════════════════════════════════════════════
status_html = (
    f'<span class="badge badge-green"><span class="bdot"></span>'
    f'{doc_count} doc{"s" if doc_count!=1 else ""} ready</span>'
    if ready else
    '<span class="badge badge-red"><span class="bdot"></span>No documents indexed</span>'
)
st.markdown(f"""
<div class="navbar">
    <div class="navbar-brand">
        <div class="navbar-icon">🤖</div>
        <div>
            <div class="navbar-title">AI Chatbot</div>
            <div class="navbar-sub">LangChain · FAISS (local) · AI Powered</div>
        </div>
    </div>
    {status_html}
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TWO-COLUMN LAYOUT  (left = upload panel | right = chat)
# ══════════════════════════════════════════════════════════════════════════════
left_col, right_col = st.columns([1, 2.2])


# ── LEFT PANEL ────────────────────────────────────────────────────────────────
with left_col:
    st.markdown("---")

    # ── API Key status ────────────────────────────────────────────────────────
    st.markdown('<div class="panel-section">🔑 API Key</div>', unsafe_allow_html=True)
    if key_ok:
        masked = _raw_key[:10] + "…" + _raw_key[-4:]
        st.markdown(f'<div class="key-ok">✅ &nbsp;Loaded from .env &nbsp;({masked})</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="key-err">❌ &nbsp;API key not found in .env</div>',
                    unsafe_allow_html=True)
        st.info("Create a `.env` file in your project folder:\n```\nOPENAI_API_KEY=sk-proj-...\n```")

    st.markdown("")

    # ── Local storage info ────────────────────────────────────────────────────
    si = rag_pipeline.store_info()
    st.markdown('<div class="panel-section">📁 Local FAISS Storage</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="store-info">
        <div class="store-label">{'✅ INDEX EXISTS' if si['exists'] else '⬜ NO INDEX YET'}</div>
        <div class="store-path">📂 {si['path']}</div>
        <div style="font-size:10px;color:var(--text-3);margin-top:3px;">💾 {si['size_mb']} MB on disk</div>
    </div>
    """, unsafe_allow_html=True)

    # ── PDF Upload ────────────────────────────────────────────────────────────
    st.markdown('<div class="panel-section">📂 Upload PDF</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="Choose a PDF file",
        type=["pdf"],
        key="pdf_uploader",
    )

    if uploaded is not None:
        st.success(f"📄 **{uploaded.name}** — {round(uploaded.size/1024, 1)} KB")

        if key_ok:
            if st.button(
                "⚡  Index into Local FAISS",
                type="primary",
                use_container_width=True,
                key="index_btn",
            ):
                prog = st.progress(0.0, text="Starting…")
                def _cb(pct, msg): prog.progress(float(pct), text=msg)

                with st.spinner("Processing PDF…"):
                    meta = rag_pipeline.ingest_pdf(
                        uploaded.getvalue(), uploaded.name, progress_cb=_cb
                    )
                prog.empty()

                if meta.get("cached"):
                    st.info("Already indexed — reusing FAISS vectors.")
                else:
                    st.success(
                        f"✅ {meta['chunks']} chunks from "
                        f"{meta['pages']} pages saved!"
                    )

                st.session_state.doc_meta[uploaded.name] = meta

                try:
                    chain, ret = rag_pipeline.build_rag_chain()
                    st.session_state.chain     = chain
                    st.session_state.retriever = ret
                except Exception as e:
                    st.error(f"Chain error: {e}")

                st.rerun()
        else:
            st.warning("⚠️ Set API key in .env first.")

    st.markdown("---")

    # ── Indexed documents ─────────────────────────────────────────────────────
    if st.session_state.doc_meta:
        st.markdown('<div class="panel-section">📚 Indexed Documents</div>', unsafe_allow_html=True)

        tp = sum(m.get("pages",0)  for m in st.session_state.doc_meta.values())
        tc = sum(m.get("chunks",0) for m in st.session_state.doc_meta.values())
        try:
            _s   = rag_pipeline.load_vector_store()
            vecs = _s.index.ntotal if _s else tc
        except Exception:
            vecs = tc

        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-box"><div class="stat-v">{len(st.session_state.doc_meta)}</div><div class="stat-l">DOCS</div></div>
            <div class="stat-box"><div class="stat-v">{tp}</div><div class="stat-l">PAGES</div></div>
            <div class="stat-box"><div class="stat-v">{vecs}</div><div class="stat-l">VECTORS</div></div>
        </div>
        """, unsafe_allow_html=True)

        for fname, meta in st.session_state.doc_meta.items():
            short  = fname if len(fname) <= 30 else fname[:27] + "…"
            stored = meta.get("stored_at", si["path"])
            st.markdown(f"""
            <div class="doc-card">
                <div class="doc-card-name">📄 {short}</div>
                <div class="doc-card-meta">{meta.get('pages','?')} pages · {meta.get('chunks','?')} chunks</div>
                <div class="doc-card-path">📂 {stored}</div>
                <span class="doc-card-badge">✓ FAISS indexed</span>
            </div>
            """, unsafe_allow_html=True)

        if st.button("🗑  Delete FAISS Index", use_container_width=True, key="del_btn"):
            rag_pipeline.reset_store()
            st.session_state.doc_meta  = {}
            st.session_state.messages  = []
            st.session_state.chain     = None
            st.session_state.retriever = None
            st.rerun()

    with st.expander("ℹ️ How it works"):
        st.markdown("""
        1. PDF → **pypdf** text extraction  
        2. **LangChain** text splitter (600 chars)  
        3. TF-IDF embeddings → 512-dim vectors  
        4. **FAISS** `save_local()` → `~/.ai_chatbot/`  
        5. Query → cosine top-5 retrieval  
        6. **AI Model** via LangChain LCEL  
        7. API key from **.env** file
        """)


# ── RIGHT PANEL (Chat) ────────────────────────────────────────────────────────
with right_col:

    # Welcome or chat messages
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome">
            <div class="welcome-icon">💬</div>
            <div class="welcome-h">Ready to answer your questions</div>
            <div class="welcome-p">
                Upload a PDF on the left → click <b>Index into Local FAISS</b> →
                then ask anything about your document below.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="chat-messages">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            role    = msg["role"]
            content = msg["content"]
            ts      = fmt_time(msg.get("time"))
            sources = msg.get("sources", [])

            if role == "user":
                st.markdown(f"""
                <div class="msg-row user">
                    <div class="av av-user">👤</div>
                    <div class="bubble-col">
                        <div class="bubble bubble-user">{content}</div>
                        <div class="msg-time">{ts}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                safe  = (content.replace("&","&amp;").replace("<","&lt;")
                                .replace(">","&gt;").replace("\n","<br>"))
                chips = "".join(
                    f'<span class="src-chip">📄 {s} · p.{p}</span>'
                    for s, p in dict.fromkeys(
                        (m.get("source","?"), m.get("page","?")) for m in sources
                    )
                )
                chips_html = f'<div class="src-row">{chips}</div>' if chips else ""
                st.markdown(f"""
                <div class="msg-row">
                    <div class="av av-ai">🤖</div>
                    <div class="bubble-col">
                        <div class="bubble bubble-ai">{safe}{chips_html}</div>
                        <div class="msg-time">{ts}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Chat input ─────────────────────────────────────────────────────────
    st.markdown("---")
    with st.form("chat_form", clear_on_submit=True):
        c1, c2 = st.columns([9, 1])
        with c1:
            user_input = st.text_input(
                label            = "Message",
                label_visibility = "collapsed",
                placeholder      = (
                    "Ask anything about your PDF…"
                    if ready else
                    "⬅  Upload a PDF on the left and set your API key first…"
                ),
                disabled=not ready,
            )
        with c2:
            submitted = st.form_submit_button(
                "Send ↗", type="primary",
                use_container_width=True, disabled=not ready,
            )

    if submitted and user_input.strip() and ready:
        query = user_input.strip()
        st.session_state.messages.append({
            "role":"user","content":query,"time":datetime.now()
        })

        if st.session_state.chain is None:
            try:
                chain, ret = rag_pipeline.build_rag_chain()
                st.session_state.chain     = chain
                st.session_state.retriever = ret
            except Exception as e:
                st.session_state.messages.append({
                    "role":"assistant","content":f"⚠️ {e}","time":datetime.now()
                })
                st.rerun()

        with st.spinner("Searching and generating answer…"):
            try:
                answer   = st.session_state.chain.invoke(query)
                src_docs = rag_pipeline.get_sources(st.session_state.retriever, query)
                metas    = [d.metadata for d in src_docs]
            except Exception as e:
                answer, metas = f"⚠️ Error: {e}", []

        st.session_state.messages.append({
            "role":"assistant","content":answer,
            "sources":metas,"time":datetime.now(),
        })
        st.rerun()