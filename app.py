import os
import re
from io import StringIO
import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(
    page_title="NEXA AI · Hotel Agentic RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# MIDNIGHT BLACK + ELECTRIC PURPLE + NEON BLUE THEME
# ==========================================================
st.markdown(
    """
    <style>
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

        .hotel-card {
            padding: 18px 20px;
            border-radius: 16px;
            background: rgba(9, 13, 28, 0.88);
            border: 1px solid rgba(139, 92, 246, 0.25);
            margin-bottom: 12px;
            transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
        }

        .hotel-card:hover {
            border-color: #00e5ff;
            box-shadow: 0 0 22px rgba(0, 229, 255, 0.16);
            transform: translateY(-1px);
        }

        .hotel-name {
            font-size: 18px;
            font-weight: 600;
            color: #f8fafc;
        }

        .rating-chip {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #00e5ff;
            background: rgba(0, 229, 255, 0.14);
            border: 1px solid rgba(0, 229, 255, 0.4);
        }

        .price-now {
            font-size: 19px;
            font-weight: 700;
            color: #c084fc;
        }

        .price-old {
            font-size: 13px;
            color: #64748b;
            text-decoration: line-through;
            margin-left: 8px;
        }

        .hotel-review {
            color: #cbd5e1;
            font-size: 13.5px;
            margin-top: 10px;
            line-height: 1.5;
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
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# SIDEBAR: SINGLE CSV UPLOADER & CONTROLS
# ==========================================================
with st.sidebar:
    st.markdown("### ⚡ NEXA Control Deck")
    LOCAL_CSV = "hotels_ready.csv"
    uploaded_file = st.file_uploader("Upload Hotels CSV", type=["csv"])
    k = st.slider("Top Results (k)", 1, 10, 5)
    view_mode = st.radio("Result View", ["NEXA Cards", "Data Table"], index=0)
    st.divider()
    st.caption("Supervisor → PriceAgent → RatingStarAgent → FAISS SemanticAgent → Verifier")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    source_label = uploaded_file.name
elif os.path.exists(LOCAL_CSV):
    df = pd.read_csv(LOCAL_CSV)
    source_label = LOCAL_CSV
else:
    st.markdown(
        """
        <div class="nexa-hero">
            <div class="nexa-badge">● NEXA AI · Standby</div>
            <h1 class="nexa-title">Hierarchical Agentic Hotel RAG</h1>
            <p class="nexa-sub">Left sidebar (<b>NEXA Control Deck</b>) se apni Hotels CSV upload karo — embeddings aur multi-agent routing turant active ho jayenge.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ==========================================================
# NUMERIC CLEANING & FAISS INDEX
# ==========================================================
if "Discounted_Price" in df.columns:
    df["Price_Num"] = (
        df["Discounted_Price"]
        .astype(str)
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", "0")
        .astype(int)
    )
else:
    df["Price_Num"] = 0

if "Rating_out_of_5" in df.columns:
    df["Rating_Num"] = pd.to_numeric(df["Rating_out_of_5"], errors="coerce")
else:
    df["Rating_Num"] = float("nan")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def build_retriever_cached(csv_signature: str, records_json: str):
    records = pd.read_json(StringIO(records_json), orient="records")
    docs = []
    for i, row in records.iterrows():
        text = (
            f"Hotel: {row.get('Hotel', 'N/A')} | "
            f"Rating_out_of_5: {row.get('Rating_out_of_5', 'N/A')} | "
            f"Original_Price: {row.get('Original_Price', 'N/A')} | "
            f"Discounted_Price: {row.get('Discounted_Price', 'N/A')} | "
            f"Review: {row.get('Review', 'N/A')}"
        )
        docs.append(Document(page_content=text, metadata={"row": int(i)}))
    vectorstore = FAISS.from_documents(docs, load_embeddings())
    return vectorstore.as_retriever(search_kwargs={"k": 10})

sig = f"{source_label}_{len(df)}_{list(df.columns)}"
retriever = build_retriever_cached(sig, df.to_json(orient="records"))

# ==========================================================
# HERO + TELEMETRY METRICS
# ==========================================================
st.markdown(
    """
    <div class="nexa-hero">
        <div class="nexa-badge">● NEXA AI · Midnight Neural Engine</div>
        <h1 class="nexa-title">Hotel Intelligence & RAG Console</h1>
        <p class="nexa-sub">Natural Hinglish queries ko budget, rating, star tier, aur FAISS semantic similarity ke hisaab se route karta hai.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Indexed Hotels</div><div class="nexa-metric-val">{len(df)}</div></div>', unsafe_allow_html=True)
with m2:
    avg_r = f"{df['Rating_Num'].mean():.2f} / 5" if df["Rating_Num"].notna().any() else "N/A"
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Avg Rating</div><div class="nexa-metric-val">{avg_r}</div></div>', unsafe_allow_html=True)
with m3:
    min_p = f"₹{int(df['Price_Num'][df['Price_Num'] > 0].min()):,}" if (df["Price_Num"] > 0).any() else "N/A"
    st.markdown(f'<div class="nexa-metric"><div class="nexa-metric-label">Starting Fare</div><div class="nexa-metric-val">{min_p}</div></div>', unsafe_allow_html=True)

st.write("")

# ==========================================================
# QUICK PROMPTS
# ==========================================================
presets = [
    "muje jaipur me airport ke pass wale hotel btao",
    "jaipur me 5000 se kam aur 4+ rating hotel",
    "5 star swimming pool hotel jaipur",
]
if "query_text" not in st.session_state:
    st.session_state.query_text = presets[0]

p_cols = st.columns(3)
for idx, preset in enumerate(presets):
    if p_cols[idx].button(f"⚡ {preset[:32]}...", key=f"preset_{idx}", use_container_width=True):
        st.session_state.query_text = preset

question = st.text_input(
    "Command Prompt",
    key="query_text",
    placeholder="Jaipur me 3000 ke andar 4+ rating ya airport ke pass hotel...",
)
run_clicked = st.button("⚡ Execute NEXA Agent", use_container_width=False)

# ==========================================================
# HIERARCHICAL SUB-AGENTS
# ==========================================================
def price_agent(data: pd.DataFrame, q_low: str):
    m = re.search(r"\b(\d{3,6})\b", q_low)
    if not m:
        return data, None, False
    budget = int(m.group(1))
    is_under = any(w in q_low for w in ["chota", "kam", "andar", "under", "below", "less", "tak", "max", "sasta"])
    is_over = any(w in q_low for w in ["bada", "zyada", "upar", "above", "over", "greater", "more", "mahnga"])
    if is_under:
        return data[data["Price_Num"] <= budget], f"Price ≤ ₹{budget:,}", False
    if is_over:
        return data[data["Price_Num"] >= budget], f"Price ≥ ₹{budget:,}", False
    return data.assign(diff=(data["Price_Num"] - budget).abs()), f"Price ≈ ₹{budget:,} (closest)", True

def rating_star_agent(data: pd.DataFrame, q_low: str):
    logs = []
    out = data.copy()
    rating_match = re.search(
        r"(\d(?:\.\d)?)\s*\+|\babove\s+(\d(?:\.\d)?)|\b(\d(?:\.\d)?)\s*(?:ki\s+)?rating\b",
        q_low,
    )
    if rating_match:
        min_r = float(rating_match.group(1) or rating_match.group(2) or rating_match.group(3))
        out = out[out["Rating_Num"] >= min_r]
        logs.append(f"Rating ≥ {min_r}")
    star_match = re.search(r"\b([3-5])\s*[-]?\s*star\b", q_low)
    if star_match and "Review" in out.columns:
        star_num = star_match.group(1)
        out = out[out["Review"].astype(str).str.contains(rf"\b{star_num}\s*[-]?\s*star\b", case=False, na=False)]
        logs.append(f"{star_num}-Star")
    return out, logs

def semantic_rag_agent(data: pd.DataFrame, query: str, top_k: int):
    matched_docs = retriever.invoke(query)
    rows = [d.metadata["row"] for d in matched_docs if d.metadata.get("row") in data.index]
    return data.loc[rows].head(top_k) if rows else data.head(top_k)

def run_hierarchical_agent(query: str, top_k: int):
    q_low = query.lower()
    trace = []
    current_df = df.copy()
    has_numeric = False
    sort_by_diff = False

    price_df, price_note, sort_by_diff = price_agent(current_df, q_low)
    if price_note:
        trace.append(f"PriceAgent · {price_note} → {len(price_df)} matches")
        current_df = price_df
        has_numeric = True

    rs_df, rs_notes = rating_star_agent(current_df, q_low)
    if rs_notes:
        trace.append(f"RatingStarAgent · {', '.join(rs_notes)} → {len(rs_df)} matches")
        current_df = rs_df
        has_numeric = True

    semantic_keywords = ["airport", "station", "pool", "swimming", "spa", "gym", "wifi", "restaurant", "luxury", "family", "heritage"]
    needs_semantic = any(kw in q_low for kw in semantic_keywords) or not has_numeric
    if needs_semantic and not current_df.empty:
        sem_df = semantic_rag_agent(current_df, query, top_k=max(top_k, 5))
        trace.append(f"SemanticRAGAgent · FAISS re-rank → {len(sem_df)} matches")
        current_df = sem_df

    if current_df.empty:
        trace.append("VerifierAgent · 0 exact matches → closest fallback activated")
        m = re.search(r"\b(\d{3,6})\b", q_low)
        if m:
            target = int(m.group(1))
            current_df = df.assign(diff=(df["Price_Num"] - target).abs()).sort_values("diff").head(top_k)
        else:
            current_df = df.sort_values("Rating_Num", ascending=False).head(top_k)
    elif sort_by_diff and "diff" in current_df.columns:
        current_df = current_df.sort_values("diff").head(top_k)
    elif has_numeric and not needs_semantic:
        current_df = current_df.sort_values("Price_Num", ascending=True).head(top_k)
    else:
        current_df = current_df.head(top_k)

    return current_df, trace

# ==========================================================
# EXECUTION & RENDER
# ==========================================================
if run_clicked and question.strip():
    result_df, trace = run_hierarchical_agent(question, k)

    st.markdown("### 🧠 Agent Execution Trace")
    for step in trace:
        st.markdown(f'<div class="agent-pill">{step}</div>', unsafe_allow_html=True)

    st.markdown("### 🏨 Matched Properties")
    if view_mode == "Data Table":
        display_cols = [c for c in ["Hotel", "Rating_out_of_5", "Original_Price", "Discounted_Price", "Review"] if c in result_df.columns]
        st.dataframe(result_df[display_cols], use_container_width=True)
    else:
        for _, row in result_df.iterrows():
            hotel = row.get("Hotel", "Unknown Hotel")
            rating = row.get("Rating_out_of_5", "N/A")
            disc = row.get("Discounted_Price", "")
            orig = row.get("Original_Price", "")
            review = row.get("Review", "")
            st.markdown(
                f"""
                <div class="hotel-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
                        <div class="hotel-name">{hotel}</div>
                        <div class="rating-chip">★ {rating} / 5</div>
                    </div>
                    <div style="margin-top:8px;">
                        <span class="price-now">{disc}</span>
                        <span class="price-old">{orig}</span>
                    </div>
                    <div class="hotel-review">{review}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
