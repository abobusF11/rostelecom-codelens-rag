"""
CodeLens RAG — Streamlit web application.

A premium UI for semantic code search with hybrid retrieval,
syntax highlighting, metrics dashboard, and optional LLM answers.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

from src.config import (
    DEFAULT_ALPHA,
    EVAL_QUESTIONS,
    INDEX_CACHE,
    SAMPLE_QUERIES,
    SCORE_SCRIPT,
    TOP_K,
)
from src.embeddings import EmbeddingIndex, EmbeddingModel
from src.indexer import index_codebase
from src.llm import generate_answer, is_ollama_available
from src.search import HybridSearchEngine

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CodeLens RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent


# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.main-header h1 {
    color: #fff;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: rgba(255, 255, 255, 0.7);
    font-size: 1rem;
    margin: 0.5rem 0 0;
}

/* Result card */
.result-card {
    background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}
.result-card:hover {
    border-color: rgba(99, 102, 241, 0.6);
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.15);
    transform: translateY(-2px);
}
.result-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.8rem;
}
.result-rank {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    font-weight: 700;
    padding: 0.3rem 0.7rem;
    border-radius: 8px;
    font-size: 0.85rem;
}
.result-score {
    color: #10b981;
    font-weight: 600;
    font-size: 0.9rem;
}
.result-path {
    color: #94a3b8;
    font-size: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
}
.result-name {
    color: #e2e8f0;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0.3rem 0;
}
.result-type {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 500;
    margin-right: 0.5rem;
}
.type-function { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }
.type-class { background: rgba(168, 85, 247, 0.2); color: #c084fc; }
.type-method { background: rgba(34, 197, 94, 0.2); color: #4ade80; }

/* Metrics card */
.metric-card {
    background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
}
.metric-value {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-top: 0.3rem;
}

/* LLM answer */
.llm-answer {
    background: linear-gradient(145deg, #0f172a 0%, #1e1b4b 100%);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    color: #e2e8f0;
    line-height: 1.6;
}
.llm-badge {
    background: linear-gradient(135deg, #8b5cf6, #6366f1);
    color: white;
    padding: 0.2rem 0.7rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 0.8rem;
    display: inline-block;
}

/* Sidebar styling */
.sidebar-section {
    background: rgba(99, 102, 241, 0.05);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Initialization (cached) ──────────────────────────────────────────────
@st.cache_resource(show_spinner="🔧 Loading embedding model...")
def load_model():
    return EmbeddingModel()


@st.cache_resource(show_spinner="📦 Building search index...")
def load_index_and_engine(_model, alpha):
    emb_index = EmbeddingIndex()
    if not emb_index.load(INDEX_CACHE):
        chunks = index_codebase()
        emb_index.build(chunks, _model)
        emb_index.save(INDEX_CACHE)
    engine = HybridSearchEngine(emb_index, _model, alpha=alpha)
    return emb_index, engine


def get_engine(alpha: float):
    """Get or rebuild the search engine with the given alpha."""
    model = load_model()
    _, engine = load_index_and_engine(model, alpha)
    engine.alpha = alpha
    return engine


# ── Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔍 CodeLens RAG</h1>
    <p>Semantic code search across the <strong>gymhero</strong> codebase — powered by hybrid retrieval (FAISS + BM25 + RRF)</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### 🔎 Search Parameters")
    alpha = st.slider(
        "Dense/Sparse balance (α)",
        min_value=0.0, max_value=1.0, value=DEFAULT_ALPHA, step=0.05,
        help="α = 1.0 → pure vector search, α = 0.0 → pure BM25",
    )
    use_enhancement = st.checkbox("🌐 Query enhancement (bilingual)", value=True,
                                   help="Expand Russian queries with English domain terms")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### 🤖 LLM Settings")
    ollama_available = is_ollama_available()
    if ollama_available:
        use_llm = st.checkbox("Generate LLM answer", value=True)
        st.success("Ollama connected ✓")
    else:
        use_llm = False
        st.info("Ollama not detected. LLM answers disabled.\n\nTo enable: `ollama serve`")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### 📊 Index Info")
    try:
        engine = get_engine(alpha)
        st.metric("Total chunks", len(engine.index.chunks))
        chunk_types = {}
        for c in engine.index.chunks:
            chunk_types[c.chunk_type] = chunk_types.get(c.chunk_type, 0) + 1
        for ct, count in sorted(chunk_types.items()):
            st.caption(f"  {ct}: {count}")
    except Exception:
        st.warning("Index not yet loaded")
    st.markdown('</div>', unsafe_allow_html=True)


# ── Tabs ──────────────────────────────────────────────────────────────────
tab_search, tab_metrics, tab_examples = st.tabs(["🔍 Search", "📊 Metrics", "📝 Examples"])


# ── Tab: Search ───────────────────────────────────────────────────────────
with tab_search:
    query = st.text_input(
        "Enter your query about the codebase",
        placeholder="e.g. как в проекте создаётся токен доступа?",
        key="search_query",
    )

    if query:
        engine = get_engine(alpha)
        t_start = time.time()
        results = engine.search(
            query, top_k=TOP_K, alpha=alpha, use_enhancement=use_enhancement,
        )
        elapsed = time.time() - t_start

        st.caption(f"⏱ {elapsed:.3f}s — {len(results)} results")

        for r in results:
            type_class = f"type-{r.chunk.chunk_type}"
            score_pct = min(r.score * 100 / 0.05, 100)  # normalize for display

            st.markdown(f"""
            <div class="result-card">
                <div class="result-header">
                    <span class="result-rank">#{r.rank}</span>
                    <span class="result-score">Score: {r.score:.4f}</span>
                </div>
                <div class="result-path">📁 {r.chunk.file_path}</div>
                <div class="result-name">
                    <span class="result-type {type_class}">{r.chunk.chunk_type}</span>
                    {r.chunk.name}
                    <span style="color: #64748b; font-size: 0.8rem;">
                        (lines {r.chunk.start_line}–{r.chunk.end_line})
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"📄 Source code — `{r.chunk.chunk_id}`", expanded=(r.rank <= 2)):
                st.code(r.chunk.source_code, language="python", line_numbers=True)
                if r.chunk.docstring:
                    st.markdown(f"**Docstring:** {r.chunk.docstring[:300]}")

        # ── LLM answer ────────────────────────────────────────────────
        if use_llm and results:
            with st.spinner("🤖 Generating LLM answer..."):
                answer = generate_answer(query, [r.chunk for r in results])
                if answer:
                    st.markdown(f"""
                    <div class="llm-answer">
                        <span class="llm-badge">🤖 LLM Answer</span>
                        <div style="margin-top: 0.8rem;">{answer}</div>
                    </div>
                    """, unsafe_allow_html=True)


# ── Tab: Metrics ──────────────────────────────────────────────────────────
with tab_metrics:
    st.markdown("### 📊 Precision@5 Evaluation")
    st.markdown("Run the evaluation on all 15 questions from `eval_questions.json`")

    col_run, col_alpha = st.columns([1, 1])
    with col_alpha:
        eval_alpha = st.slider("Alpha for evaluation", 0.0, 1.0, alpha, 0.05,
                               key="eval_alpha")

    with col_run:
        run_eval = st.button("🚀 Run Evaluation", type="primary", use_container_width=True)

    if run_eval:
        engine = get_engine(eval_alpha)
        questions = json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8"))

        eval_results = []
        per_question_details = []

        progress = st.progress(0, text="Evaluating...")

        for i, q in enumerate(questions):
            qid = q["question_id"]
            search_results = engine.search(
                q["query"], top_k=TOP_K, alpha=eval_alpha,
                use_enhancement=use_enhancement,
            )
            top5_ids = [r.chunk.chunk_id for r in search_results]
            while len(top5_ids) < 5:
                top5_ids.append("")

            eval_results.append({
                "question_id": qid,
                "top_5_chunks": top5_ids[:5],
            })

            correct = q.get("correct_chunk_ids", [])
            found = sum(1 for cid in top5_ids[:5] if cid in correct)
            per_question_details.append({
                "qid": qid,
                "query": q["query"],
                "difficulty": q.get("difficulty", "?"),
                "language": q.get("language", "?"),
                "found": found,
                "total": len(correct),
                "score": found / min(5, len(correct)) if correct else 0,
                "top5": top5_ids[:5],
                "correct": correct,
            })

            progress.progress((i + 1) / len(questions),
                              text=f"Evaluated {i+1}/{len(questions)}")

        # Save and score
        results_path = PROJECT_ROOT / "results.json"
        results_path.write_text(
            json.dumps(eval_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Run score.py
        score_result = subprocess.run(
            [sys.executable, str(SCORE_SCRIPT),
             "--predictions", str(results_path),
             "--questions", str(EVAL_QUESTIONS)],
            capture_output=True, text=True,
        )

        # Parse total score
        total_score = 0.0
        for line in score_result.stdout.splitlines():
            if line.strip().startswith("Total score:"):
                total_score = float(line.strip().split(":")[1].strip())

        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{total_score:.1%}</div>
                <div class="metric-label">Precision@5</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            easy_scores = [d["score"] for d in per_question_details if d["difficulty"] == "easy"]
            easy_avg = sum(easy_scores) / len(easy_scores) if easy_scores else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{easy_avg:.1%}</div>
                <div class="metric-label">Easy ({len(easy_scores)} questions)</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            hard_scores = [d["score"] for d in per_question_details if d["difficulty"] == "hard"]
            hard_avg = sum(hard_scores) / len(hard_scores) if hard_scores else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{hard_avg:.1%}</div>
                <div class="metric-label">Hard ({len(hard_scores)} questions)</div>
            </div>
            """, unsafe_allow_html=True)

        # Full score.py output
        st.markdown("#### 📋 Detailed Score Output")
        st.code(score_result.stdout, language="text")

        # Per-question breakdown
        st.markdown("#### 🔬 Per-Question Analysis")
        for d in per_question_details:
            status = "✅" if d["score"] == 1.0 else ("⚠️" if d["score"] > 0 else "❌")
            with st.expander(
                f"{status} {d['qid']} [{d['difficulty']}, {d['language']}] "
                f"— {d['found']}/{d['total']} ({d['score']:.0%})"
            ):
                st.markdown(f"**Query:** {d['query']}")
                st.markdown(f"**Expected:** `{'`, `'.join(d['correct'])}`")
                st.markdown(f"**Got:** `{'`, `'.join(d['top5'])}`")
                matched = [c for c in d['top5'] if c in d['correct']]
                missed = [c for c in d['correct'] if c not in d['top5']]
                if matched:
                    st.success(f"Matched: {', '.join(matched)}")
                if missed:
                    st.error(f"Missed: {', '.join(missed)}")


# ── Tab: Examples ─────────────────────────────────────────────────────────
with tab_examples:
    st.markdown("### 📝 Sample Queries")
    st.markdown("Click any query to search for it. Includes 3 negative examples "
                "(features not in gymhero).")

    if SAMPLE_QUERIES.exists():
        queries = [
            line.strip()
            for line in SAMPLE_QUERIES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Identify negative queries (blockchain, WebSocket, rate limiting)
        negative_keywords = ["blockchain", "websocket", "rate limit", "кеширование",
                             "OAuth2 social", "rate limiting"]

        for i, q in enumerate(queries):
            is_negative = any(kw.lower() in q.lower() for kw in negative_keywords)
            label = f"⚠️ {q}" if is_negative else q

            if st.button(label, key=f"sample_{i}", use_container_width=True):
                st.session_state["search_query"] = q
                st.rerun()
