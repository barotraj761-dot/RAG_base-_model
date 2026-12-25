import os
import re
from io import StringIO
import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(
    page_title="NEXA AI · Universal CSV Agentic RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# MIDNIGHT BLACK + ELECTRIC PURPLE + NEON BLUE THEME
# (No leading spaces inside <style> so Markdown renders CSS properly)
# ==========================================================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

.stApp {
    font-family: 'Space Grotesk', sans-serif;
    background:
        radial-gradient(circle at 14% 10%, rgba(0, 229, 255, 0.16), transparent 36%),
        radial-gradient(circle at 86% 12%, rgba(139, 92, 246, 0.22), transparent 40%),
        linear-gradient(180deg, #04050a 0%, #070913 55%, #04050a 100%);
    color: #eef2ff;
}
[data-testid="stSidebar"] {
    background: rgba(6, 8, 18, 0.94);
    border-right: 1px solid rgba(139, 92, 246, 0.26);
}
.nexa-hero {
    padding: 24px 28px;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(10, 14, 30, 0.92), rgba(20, 13, 42, 0.78));
    border: 1px solid rgba(0, 229, 255, 0.32);
    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.6), 0 0 28px rgba(139, 92, 246, 0.16);
    margin-bottom: 18px;
}
.nexa-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #00e5ff;
    background: rgba(0, 229, 255, 0.12);
    border: 1px solid rgba(0, 229, 255, 0.38);
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}
.nexa-title {
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #ffffff 0%, #00e5ff 48%, #a855f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.nexa-sub {
    color: #a5b4fc;
    font-size: 14px;
    margin-top: 6px;
}
.col-chip {
    display: inline-block;
    padding: 5px 12px;
    margin: 4px 6px 4px 0;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #00e5ff;
    background: rgba(0, 229, 255, 0.10);
    border: 1px solid rgba(0, 229, 255, 0.35);
}
.nexa-metric {
    padding: 14px 16px;
    border-radius: 14px;
    background: rgba(9, 13, 28, 0.85);
    border: 1px solid rgba(139, 92, 246, 0.25);
}
.nexa-metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
}
.nexa-metric-val {
    font-size: 20px;
    font-weight: 700;
    color: #00e5ff;
    margin-top: 4px;
}
.agent-pill {
    padding: 10px 14px;
    border-radius: 12px;
    background: rgba(10, 14, 30, 0.88);
    border-left: 3px solid #a855f7;
    border-top: 1px solid rgba(0, 229, 255, 0.16);
    border-right: 1px solid rgba(139, 92, 246, 0.16);
    border-bottom: 1px solid rgba(139, 92, 246, 0.16);
    margin-bottom: 8px;
    font-size: 13.5px;
    color: #e2e8f0;
}
.data-card {
    padding: 18px 20px;
    border-radius: 16px;
    background: rgba(9, 13, 28, 0.88);
    border: 1px solid rgba(139, 92, 246, 0.28);
    margin-bottom: 12px;
}
.data-card:hover {
    border-color: #00e5ff;
    box-shadow: 0 0 22px rgba(0, 229, 255, 0.16);
}
.card-title {
    font-size: 18px;
    font-weight: 600;
    color: #f8fafc;
    margin-bottom: 10px;
}
.kv-row {
    display: flex;
    gap: 10px;
    padding: 4px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 13.5px;
}
.kv-key {
    min-width: 140px;
    color: #a5b4fc;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
}
.kv-val {
    color: #e2e8f0;
}
.stTextInput > div > div > input {
    background: rgba(9, 13, 28, 0.92) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(0, 229, 255, 0.4) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
}
.stButton > button {
    background: linear-gradient(90deg, #00b8ff 0%, #8b5cf6 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.2rem !important;
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.35);
}
</style>""", unsafe_allow_html=True)

# ==========================================================
# SIDEBAR: UPLOAD ANY CSV
# ==========================================================
with st.sidebar:
    st.markdown("### ⚡ NEXA Control Deck")
    uploaded_file = st.file_uploader("Upload Any CSV", type=["csv"])
    k = st.slider("Top Results (k)", 1, 20, 5)
    view_mode = st.radio("Result View", ["Dynamic Cards", "Data Table"], index=0)
    st.divider()
    st.caption("Auto-Schema Discovery → FAISS Semantic Agent → Full Column Renderer")

if uploaded_file is None:
    st.markdown("""<div class="nexa-hero">
<div class="nexa-badge">● NEXA AI · Standby</div>
<h1 class="nexa-title">Universal CSV Agentic RAG</h1>
<p class="nexa-sub">Left sidebar se koi bhi CSV upload karo — app automatically saare column names detect karega aur unka data frontend par show kar dega.</p>
</div>""", unsafe_allow_html=True)
    st.stop()

# ==========================================================
# STEP 1: READ CSV & ACCESS ALL COLUMN NAMES SAFELY
# ==========================================================
try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"CSV read karne me error aaya: {e}")
    st.stop()

if df.empty or len(df.columns) == 0:
    st.warning("Uploaded CSV khali hai ya isme koi column nahi mila.")
    st.stop()

all_columns = [str(c).strip() for c in df.columns]
df.columns = all_columns
df = df.reset_index(drop=True)

# Hero + Telemetry
st.markdown("""<div class="nexa-hero">
<div class="nexa-badge">● NEXA AI · Schema Auto-Detected</div>
<h1 class="nexa-title">Universal Data Intelligence & RAG</h1>
<p class="nexa-sub">Har upload kiye gaye CSV ke saare columns automatically index aur render hote hain — zero hardcoding, zero crash.</p>
</div>""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Total Rows</div><div class="nexa-metric-val">{len(df)}</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Detected Columns</div><div class="nexa-metric-val">{len(all_columns)}</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Source File</div><div class="nexa-metric-val" style="font-size:14px;">{uploaded_file.name[:22]}</div></div>', unsafe_allow_html=True)

# ==========================================================
# STEP 2: SHOW ALL DETECTED COLUMNS & FULL DATA ON FRONTEND
# ==========================================================
st.markdown("### 🧩 Detected Columns")
chips_html = "".join([f'<span class="col-chip">{col}</span>' for col in all_columns])
st.markdown(chips_html, unsafe_allow_html=True)

with st.expander("📋 Uploaded Data Preview (All Columns)", expanded=True):
    st.dataframe(df, use_container_width=True, hide_index=True)

# ==========================================================
# STEP 3: BUILD FAISS INDEX ACROSS ALL COLUMNS
# ==========================================================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def build_retriever_cached(csv_signature: str, records_json: str):
    records = pd.read_json(StringIO(records_json), orient="records")
    docs = []
    for i, row in records.iterrows():
        parts = [
            f"{col}: {val}"
            for col, val in row.items()
            if pd.notna(val) and str(val).strip() != ""
        ]
        text = " | ".join(parts) if parts else "Empty Row"
        docs.append(Document(page_content=text, metadata={"row": int(i)}))
    vectorstore = FAISS.from_documents(docs, load_embeddings())
    return vectorstore.as_retriever(search_kwargs={"k": 20})

sig = f"{uploaded_file.name}_{len(df)}_{all_columns}"
retriever = build_retriever_cached(sig, df.to_json(orient="records"))

# ==========================================================
# STEP 4: QUERY & DYNAMIC RENDER (SHOWS EVERY COLUMN)
# ==========================================================
st.markdown("### 🔍 Ask Anything About Your Data")
question = st.text_input(
    "Command Prompt",
    placeholder="Apne uploaded CSV ke kisi bhi column ya value ke baare me pucho...",
)
run_clicked = st.button("⚡ Search Data", use_container_width=False)

if run_clicked and question.strip():
    matched_docs = retriever.invoke(question)
    row_ids = [d.metadata.get("row") for d in matched_docs if d.metadata.get("row") in df.index]
    result_df = df.loc[row_ids].head(k) if row_ids else df.head(k)

    st.markdown(f'<div class="agent-pill">FAISS Semantic Agent · {len(all_columns)} columns scanned → {len(result_df)} top matches</div>', unsafe_allow_html=True)
    st.markdown("### 📊 Matched Records (All Columns)")

    if view_mode == "Data Table":
        st.dataframe(result_df, use_container_width=True, hide_index=True)
    else:
        title_col = all_columns[0]
        for idx, row in result_df.iterrows():
            title_val = str(row.get(title_col, f"Record #{idx}"))
            rows_html = ""
            for col in all_columns:
                val = row.get(col, "")
                val_str = "—" if pd.isna(val) or str(val).strip() == "" else str(val)
                rows_html += f'<div class="kv-row"><div class="kv-key">{col}</div><div class="kv-val">{val_str}</div></div>'

            st.markdown(f"""<div class="data-card">
<div class="card-title">{title_val}</div>
{rows_html}
</div>""", unsafe_allow_html=True)
