

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


# Project setup
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
load_dotenv(PROJECT_ROOT / ".env")

SELF_EVAL_RESULTS = PROJECT_ROOT / "src" / "evaluation" / "results" / "self_eval" / "self_eval_final_results.json"
BASIC_RAG_RESULTS = PROJECT_ROOT / "src" / "evaluation" / "results" / "baseline" / "basic_rag_results.json"
BENCHMARK_QUESTIONS = PROJECT_ROOT / "src" / "evaluation" / "benchmark_questions.json"

METRIC_LABELS = {
    "AnswerRelevancyMetric": "Answer Relevancy",
    "FaithfulnessMetric": "Faithfulness",
    "ContextualPrecisionMetric": "Context Precision",
    "ContextualRecallMetric": "Context Recall",
}


# Page configuration and CSS

st.set_page_config(
    page_title="Self-Evaluating RAG Viva Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            color: #666;
            font-size: 1.05rem;
            margin-bottom: 1.1rem;
        }
        .info-card {
            border: 1px solid rgba(128,128,128,0.22);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            background: rgba(250,250,250,0.04);
            margin-bottom: 0.8rem;
        }
        .verdict-good {
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: rgba(0, 160, 80, 0.14);
            font-weight: 700;
        }
        .verdict-warn {
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: rgba(230, 150, 0, 0.16);
            font-weight: 700;
        }
        .small-muted {
            color: #777;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Utility helpers
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_saved_results() -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    self_eval = load_json(SELF_EVAL_RESULTS)
    basic = load_json(BASIC_RAG_RESULTS)
    questions = load_json(BENCHMARK_QUESTIONS) if BENCHMARK_QUESTIONS.exists() else []
    return self_eval, basic, questions


def get_result_list(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    return payload.get("results", []) if isinstance(payload, dict) else []


def get_unique_sources(sources: Optional[List[str]]) -> List[str]:
    if not sources:
        return []
    unique = []
    for source in sources:
        if source not in unique:
            unique.append(source)
    return unique


def find_saved_answer(question: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Find an exact or close saved result for demo mode."""
    question_clean = question.strip().lower()
    if not question_clean:
        return None

    results = get_result_list(payload)
    for item in results:
        if item.get("question", "").strip().lower() == question_clean:
            return item

    # Simple fallback: return the result with the largest token overlap.
    q_tokens = set(question_clean.split())
    best_item = None
    best_score = 0
    for item in results:
        candidate_tokens = set(item.get("question", "").lower().split())
        score = len(q_tokens & candidate_tokens)
        if score > best_score:
            best_score = score
            best_item = item
    return best_item if best_score >= 3 else None


def metric_average(summary: Dict[str, Any], metric_name: str) -> Optional[float]:
    item = summary.get(metric_name, {})
    value = item.get("avg")
    return float(value) if value is not None else None


def latency_average(summary: Dict[str, Any]) -> Optional[float]:
    latency = summary.get("latency", {})
    value = latency.get("avg_seconds")
    return float(value) if value is not None else None


def as_percent(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def render_header() -> None:
    st.markdown('<div class="main-title">🧠 Self-Evaluating RAG System</div>', unsafe_allow_html=True)


def render_pipeline_steps() -> None:
    # Intentionally hidden for viva UI. Keep the function so old calls do not break if reused.
    return


def render_verdict(eval_result: Optional[Dict[str, Any]]) -> None:
    if not eval_result:
        st.markdown('<span class="verdict-warn">No runtime evaluation available</span>', unsafe_allow_html=True)
        return

    faithful = bool(eval_result.get("faithful"))
    score = eval_result.get("score", "N/A")
    css = "verdict-good" if faithful and isinstance(score, (int, float)) and score >= 7 else "verdict-warn"
    label = "Grounded / Faithful" if css == "verdict-good" else "Needs Review"
    st.markdown(f'<span class="{css}">{label} · Score: {escape(str(score))}/10</span>', unsafe_allow_html=True)


def render_answer_result(result: Dict[str, Any], title: str = "Self-Evaluating RAG Output") -> None:
    st.subheader(title)

    answer = result.get("answer") or "No answer returned."
    rewritten_query = result.get("rewritten_query") or result.get("query") or result.get("question") or "N/A"
    contexts = result.get("contexts") or []
    sources = get_unique_sources(result.get("sources") or [])
    eval_result = result.get("eval")

    top_cols = st.columns([1.3, 1, 1, 1])
    with top_cols[0]:
        render_verdict(eval_result)
    with top_cols[1]:
        st.metric("Retrieved Chunks", len(contexts))
    with top_cols[2]:
        st.metric("Unique Sources", len(sources))
    with top_cols[3]:
        st.metric("Web Fallback", "Yes" if result.get("used_web") else "No")

    st.markdown("#### Final Answer")
    st.markdown(f'<div class="info-card">{escape(answer).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

    with st.expander("Rewritten query used for retrieval", expanded=False):
        st.code(rewritten_query, language="text")

    if eval_result:
        st.markdown("#### Runtime Faithfulness Evaluation")
        c1, c2, c3 = st.columns([1, 1, 3])
        with c1:
            st.metric("Faithful", "Yes" if eval_result.get("faithful") else "No")
        with c2:
            score = eval_result.get("score", 0)
            st.metric("Score", f"{score}/10")
        with c3:
            st.write(eval_result.get("reason", "No reason provided."))
        if isinstance(eval_result.get("score"), (int, float)):
            st.progress(max(0, min(100, int(eval_result["score"] * 10))))

    st.markdown("#### Retrieved Context Chunks")
    if contexts:
        for i, context in enumerate(contexts, start=1):
            source = result.get("sources", ["Unknown"] * len(contexts))[i - 1] if i - 1 < len(result.get("sources", [])) else "Unknown"
            with st.expander(f"Chunk {i} · Source: {source}", expanded=i <= 2):
                st.write(context)
    else:
        st.info("No retrieved chunks were returned.")

    if sources:
        with st.expander("Sources used", expanded=False):
            st.dataframe(pd.DataFrame({"Source": sources}), use_container_width=True, hide_index=True)


@st.cache_resource(show_spinner="Loading live RAG models and vector database...")
def get_self_rag():
    from src.retrieval.contextual_retrieval import SelfRAG

    return SelfRAG()


@st.cache_resource(show_spinner="Loading Basic RAG baseline...")
def get_basic_rag():
    from src.retrieval.retriever import BasicRAG

    return BasicRAG()


def run_with_logs(callable_obj, *args, **kwargs):
    buffer = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(buffer):
        result = callable_obj(*args, **kwargs)
    latency = time.perf_counter() - start
    return result, buffer.getvalue(), latency


# Pages

def page_live_demo() -> None:
    self_eval, basic_eval, questions = load_saved_results()
    render_header()

    st.markdown("### Ask a Technical Question")

    saved_questions = [q.get("question", "") for q in questions if q.get("question")]
    default_question = saved_questions[0] if saved_questions else "What is Retrieval-Augmented Generation?"

    demo_mode = st.toggle(
        "Offline demo mode using saved evaluation results",
        value=True,
        help="It works without API calls and shows real saved outputs from evaluation.",
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        question = st.text_area(
            "Question",
            value=default_question,
            height=90,
            placeholder="Example: What is Retrieval-Augmented Generation?",
        )
    with col_b:
        if saved_questions:
            selected = st.selectbox("Use sample viva question", ["Custom question"] + saved_questions[:20], label_visibility="collapsed")
            if selected != "Custom question":
                question = selected
        compare_with_basic = st.checkbox("Compare with Basic RAG", value=True)
        show_logs = st.checkbox("Show execution logs", value=False)

    run_btn = st.button("Run Demo", type="primary", use_container_width=True)

    if not run_btn:
        st.info("Click **Run Demo**. Keep offline demo mode ON for a smooth experience.")
        return

    if not question.strip():
        st.warning("Please enter a question.")
        return

    if demo_mode:
        st.success("Using saved evaluation result. This is fast and safe for viva demonstration.")
        result = find_saved_answer(question, self_eval)
        if result is None:
            st.warning("No matching saved self-evaluation result found. Try one of the sample questions.")
        else:
            render_answer_result(result, "Self-Evaluating RAG Output — Saved Demo")

        if compare_with_basic:
            basic_result = find_saved_answer(question, basic_eval)
            if basic_result:
                st.divider()
                render_comparison_table(result, basic_result, self_eval, basic_eval)
                with st.expander("Basic RAG baseline answer", expanded=False):
                    render_answer_result(basic_result, "Basic RAG Baseline Output — Saved Demo")
            else:
                st.info("No matching Basic RAG saved result found for this question.")
        return

    if not os.getenv("GROQ_API_KEY"):
        st.error(
            "GROQ_API_KEY was not found. Add it to a local `.env` file first, or turn ON offline demo mode."
        )
        st.code("GROQ_API_KEY=your_groq_api_key_here", language="bash")
        return

    try:
        rag = get_self_rag()
        with st.spinner("Running Self-Evaluating RAG..."):
            result, logs, latency = run_with_logs(rag.ask_question, question, debug=False)

        if result is None:
            st.warning("The system did not return an answer. The question may be too vague or no context was found.")
        else:
            result["latency_seconds"] = round(latency, 4)
            st.success(f"Self-Evaluating RAG completed in {latency:.2f} seconds.")
            render_answer_result(result)

        if show_logs and logs:
            with st.expander("Console logs", expanded=False):
                st.code(logs, language="text")

        if compare_with_basic:
            st.divider()
            basic_rag = get_basic_rag()
            with st.spinner("Running Basic RAG baseline..."):
                basic_result, basic_logs, basic_latency = run_with_logs(basic_rag.ask_question, question)
            if basic_result:
                basic_result["latency_seconds"] = round(basic_latency, 4)
                render_comparison_table(result or {}, basic_result, self_eval, basic_eval, live=True)
                with st.expander("Basic RAG baseline answer", expanded=False):
                    render_answer_result(basic_result, "Basic RAG Baseline Output")
            if show_logs and basic_logs:
                with st.expander("Basic RAG console logs", expanded=False):
                    st.code(basic_logs, language="text")

    except Exception as exc:
        st.error("Live demo failed. Use offline demo mode.")
        st.exception(exc)


def render_comparison_table(
    self_result: Dict[str, Any],
    basic_result: Dict[str, Any],
    self_eval: Dict[str, Any],
    basic_eval: Dict[str, Any],
    live: bool = False,
) -> None:
    st.markdown("### Basic RAG vs Self-Evaluating RAG")

    rows = []
    self_summary = self_eval.get("summary", {})
    basic_summary = basic_eval.get("summary", {})

    for metric_key, label in METRIC_LABELS.items():
        basic_avg = metric_average(basic_summary, metric_key)
        self_avg = metric_average(self_summary, metric_key)
        rows.append(
            {
                "Metric": label,
                "Basic RAG Avg": as_percent(basic_avg),
                "Self-Evaluating RAG Avg": as_percent(self_avg),
                "Improvement": "N/A" if basic_avg is None or self_avg is None else f"{(self_avg - basic_avg) * 100:+.1f} pts",
            }
        )

    basic_latency = basic_result.get("latency_seconds") or latency_average(basic_summary)
    self_latency = self_result.get("latency_seconds") or latency_average(self_summary)
    rows.append(
        {
            "Metric": "Latency",
            "Basic RAG Avg": "N/A" if basic_latency is None else f"{basic_latency:.2f}s",
            "Self-Evaluating RAG Avg": "N/A" if self_latency is None else f"{self_latency:.2f}s",
            "Improvement": "Higher latency expected" if basic_latency and self_latency and self_latency > basic_latency else "N/A",
        }
    )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Basic RAG")
        st.write((basic_result.get("answer") or "No answer returned.")[:1200])
    with c2:
        st.markdown("#### Self-Evaluating RAG")
        st.write((self_result.get("answer") or "No answer returned.")[:1200])

    st.caption(
        "In viva, explain that Self-Evaluating RAG adds query rewriting, hybrid retrieval, reranking, and faithfulness checking. This improves answer relevancy and context quality, but it can increase latency."
    )


def page_evaluation_dashboard() -> None:
    self_eval, basic_eval, _ = load_saved_results()
    render_header()
    st.markdown("### Evaluation Dashboard")

    if not self_eval or not basic_eval:
        st.error("Saved evaluation JSON files were not found.")
        return

    self_summary = self_eval.get("summary", {})
    basic_summary = basic_eval.get("summary", {})

    metric_rows = []
    for metric_key, label in METRIC_LABELS.items():
        metric_rows.append(
            {
                "Metric": label,
                "Basic RAG": metric_average(basic_summary, metric_key),
                "Self-Evaluating RAG": metric_average(self_summary, metric_key),
            }
        )

    metric_df = pd.DataFrame(metric_rows).set_index("Metric")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Questions Evaluated", self_eval.get("total_questions", "N/A"))
    with c2:
        st.metric("Self Answer Relevancy", as_percent(metric_average(self_summary, "AnswerRelevancyMetric")))
    with c3:
        st.metric("Self Context Recall", as_percent(metric_average(self_summary, "ContextualRecallMetric")))
    with c4:
        st.metric("Self Avg Latency", f"{latency_average(self_summary):.2f}s" if latency_average(self_summary) else "N/A")

    st.markdown("#### Overall Metric Comparison")
    st.bar_chart(metric_df)

    comparison_rows = []
    for metric_key, label in METRIC_LABELS.items():
        basic_value = metric_average(basic_summary, metric_key)
        self_value = metric_average(self_summary, metric_key)
        comparison_rows.append(
            {
                "Metric": label,
                "Basic RAG": round(basic_value, 4) if basic_value is not None else None,
                "Self-Evaluating RAG": round(self_value, 4) if self_value is not None else None,
                "Difference": round(self_value - basic_value, 4) if basic_value is not None and self_value is not None else None,
            }
        )

    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Latency Trade-off")
    latency_df = pd.DataFrame(
        [
            {"System": "Basic RAG", "Average Latency Seconds": latency_average(basic_summary)},
            {"System": "Self-Evaluating RAG", "Average Latency Seconds": latency_average(self_summary)},
        ]
    ).set_index("System")
    st.bar_chart(latency_df)

    st.markdown("#### Category-wise Performance")
    category_df = build_category_dataframe(self_eval, basic_eval)
    if not category_df.empty:
        selected_metric = st.selectbox("Metric", list(METRIC_LABELS.values()))
        filtered = category_df[category_df["Metric"] == selected_metric].pivot(
            index="Category", columns="System", values="Average Score"
        )
        st.bar_chart(filtered)
        st.dataframe(category_df, use_container_width=True, hide_index=True)
    else:
        st.info("Category-wise metric details were not available in the saved results.")


def build_category_dataframe(self_eval: Dict[str, Any], basic_eval: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for system_name, payload in [("Basic RAG", basic_eval), ("Self-Evaluating RAG", self_eval)]:
        grouped: Dict[Tuple[str, str], List[float]] = {}
        for item in get_result_list(payload):
            category = item.get("category", "Unknown")
            scores = item.get("scores", {})
            for metric_key, label in METRIC_LABELS.items():
                score = scores.get(metric_key, {}).get("score")
                if isinstance(score, (int, float)) and score >= 0:
                    grouped.setdefault((category, label), []).append(float(score))
        for (category, label), values in grouped.items():
            rows.append(
                {
                    "System": system_name,
                    "Category": category,
                    "Metric": label,
                    "Average Score": round(sum(values) / len(values), 4),
                    "Questions": len(values),
                }
            )
    return pd.DataFrame(rows)


def page_architecture() -> None:
    render_header()
    st.markdown("### System Architecture")

    st.markdown(
        """
        ```text
        User Question
              │
              ▼
        Query Rewriting (llama-3.1-8b-instant)
              │
              ▼
        Hybrid Retrieval
        ├─ Semantic Search using BGE embeddings + ChromaDB
        └─ BM25 Keyword Retrieval
              │
              ▼
        Deduplication + Cross-Encoder Reranking
              │
              ▼
        Top Context Chunks
              │
              ▼
        Grounded Answer Generation (llama-3.3-70b-versatile)
              │
              ▼
        Runtime Faithfulness Evaluation
              │
        ┌─────┴─────┐
        ▼           ▼
        Faithful    Not Faithful
        Return      Retry with stricter grounding prompt
        ```
        """
    )

    st.markdown("### What to Explain in Viva")
    st.markdown(
        """
        - **Basic RAG** retrieves a few similar chunks and directly generates an answer.
        - **Self-Evaluating RAG** adds query rewriting, hybrid retrieval, reranking, and a faithfulness check.
        - The faithfulness evaluator checks whether the generated answer is supported by the retrieved context.
        - If the answer is not faithful, the system retries generation with stricter grounding instructions.
        - The final output shows answer, retrieved chunks, sources, and faithfulness verdict.
        """
    )

    st.markdown("### Model Stack")
    st.dataframe(
        pd.DataFrame(
            [
                {"Component": "Embedding", "Model / Tool": "BAAI/bge-base-en-v1.5"},
                {"Component": "Vector Store", "Model / Tool": "ChromaDB"},
                {"Component": "Keyword Retriever", "Model / Tool": "BM25"},
                {"Component": "Reranker", "Model / Tool": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
                {"Component": "Query Rewriter", "Model / Tool": "llama-3.1-8b-instant"},
                {"Component": "Answer Generator", "Model / Tool": "llama-3.3-70b-versatile"},
                {"Component": "Faithfulness Evaluator", "Model / Tool": "llama-3.1-8b-instant"},
                {"Component": "Evaluation", "Model / Tool": "DeepEval"},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def page_setup() -> None:
    render_header()
    st.markdown("### How to Run")

    st.markdown("#### 1. Install dependencies")
    st.code("pip install -r requirements.txt", language="bash")

    st.markdown("#### 2. Add your Groq API key for live demo")
    st.code("GROQ_API_KEY=your_groq_api_key_here", language="bash")
    st.caption("Create a local `.env` file in the project root. Do not upload or share this file.")

    st.markdown("#### 3. Start the Streamlit app")
    st.code("streamlit run app.py", language="bash")

    st.markdown("### Viva Recommendation")
    st.info(
        "Start with offline demo mode for a smooth presentation. Then, if internet and API key are working, turn offline mode OFF and run one live query."
    )

    st.markdown("### Good Viva Questions to Try")
    self_eval, _, questions = load_saved_results()
    sample_questions = [q.get("question") for q in questions[:10] if q.get("question")]
    if not sample_questions:
        sample_questions = [item.get("question") for item in get_result_list(self_eval)[:10] if item.get("question")]
    for q in sample_questions[:8]:
        st.write(f"- {q}")



# Sidebar navigation

with st.sidebar:
    st.title("Demo Menu")
    page = st.radio(
        "Choose section",
        ["Live / Offline Demo", "Evaluation Dashboard"],
    )

    st.divider()
    st.markdown("### Project Status")
    st.write("    Streamlit UI")
    st.write("    Offline saved demo")
    st.write("    Basic vs Self-RAG comparison")
    st.write("    Evaluation dashboard")
    st.write("    Retrieved chunk viewer")

    st.divider()
    if os.getenv("GROQ_API_KEY"):
        st.success("GROQ_API_KEY detected")
    else:
        st.warning("GROQ_API_KEY not detected")

if page == "Live / Offline Demo":
    page_live_demo()
elif page == "Evaluation Dashboard":
    page_evaluation_dashboard()
elif page == "Architecture":
    page_architecture()
else:
    page_setup()
