"""Research Intelligence — Streamlit UI for the existing multi-agent backend."""
import json
import os
import sys
import time
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

import os
import streamlit as st

SECRET_KEYS = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_EMBEDDING_MODEL",
    "GOOGLE_GENAI_API_VERSION",
    "TAVILY_API_KEY",
)

for key in SECRET_KEYS:
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])

st.set_page_config(page_title="Research Intelligence | Multi-Agent AI", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

# Expose cloud secrets to the backend, which reads os.environ.
for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBEDDING_MODEL", "TAVILY_API_KEY", "SERPER_API_KEY", "GOOGLE_GENAI_API_VERSION", "MAX_RESEARCH_RETRIES", "MIN_SUPPORTED_RATIO"):
    try:
        value = st.secrets.get(key)
    except (FileNotFoundError, KeyError):
        value = None
    if value is not None and str(value).strip() and not os.environ.get(key):
        os.environ[key] = str(value)

from backend.orchestrator import ResearchOrchestrator
from backend.core.citation_manager import CitationManager
from frontend.components.document_upload import render_document_upload
from frontend.components.session_manager import render_session_history

STYLE = Path(__file__).parent / "styles.css"
if STYLE.exists():
    st.markdown(f"<style>{STYLE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# Streamlit sidebar toggle: replace missing Material Symbols ligature with CSS arrow.
# This keeps the sidebar usable even when Google's icon font is blocked.
st.markdown("""<style>
[data-testid="stSidebarCollapseButton"] button,
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] button,
button[data-testid="stSidebarCollapsedControl"] {
    position: relative !important;
    min-width: 2.25rem !important;
    min-height: 2.25rem !important;
    overflow: hidden !important;
    font-size: 0 !important;
}
[data-testid="stSidebarCollapseButton"] button :is(span,svg),
button[data-testid="stSidebarCollapseButton"] :is(span,svg),
[data-testid="stSidebarCollapsedControl"] button :is(span,svg),
button[data-testid="stSidebarCollapsedControl"] :is(span,svg) {
    display: none !important;
}
[data-testid="stSidebarCollapseButton"] button::after,
button[data-testid="stSidebarCollapseButton"]::after {
    content: "❮";
    font-family: Arial, sans-serif;
    font-size: 16px;
    color: #cbd5e1;
}
[data-testid="stSidebarCollapsedControl"] button::after,
button[data-testid="stSidebarCollapsedControl"]::after {
    content: "❯";
    font-family: Arial, sans-serif;
    font-size: 16px;
    color: #cbd5e1;
}
</style>""", unsafe_allow_html=True)

PRESETS = {
    "Custom question": "",
    "AI engineering": "Compare single-agent and multi-agent AI systems for software engineering. Evaluate reliability, latency, cost, and evidence from recent benchmarks.",
    "Research literature": "Summarize the main findings, methods, limitations, and disagreements in the uploaded research papers. Cite specific evidence.",
    "Technology comparison": "Compare retrieval-augmented generation and fine-tuning, including use cases, limitations, evaluation methods, and deployment tradeoffs.",
}
STAGES = ["Router", "Researcher", "Fact-Checker", "Synthesizer"]


def header(eyebrow, title, subtitle):
    st.markdown(f'<div class="page-heading"><div class="eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def friendly_error(error):
    msg = str(error).lower()
    if "404" in msg or "not found for api version" in msg or "not supported for generatecontent" in msg:
        return "The selected Gemini model is unavailable for this API version. Check GEMINI_MODEL and list the models accessible to your API key."
    if "429" in msg or "quota" in msg or "rate limit" in msg or "resource_exhausted" in msg:
        return "The AI provider has reached a quota or rate limit. Wait and retry, or select a model with available quota."
    if "api key" in msg or "401" in msg or "403" in msg:
        return "Authentication failed. Check your Gemini API key in .env or Streamlit Secrets."
    if "timeout" in msg or "deadline" in msg:
        return "The research request timed out. Try a shorter question or fewer sources."
    return "The research request failed. Review the technical details below for troubleshooting."


def init_state():
    for key, default in {"research_result": None, "current_session_id": None, "documents_loaded": False, "research_query": "", "preset": "Custom question", "page": "Research"}.items():
        if key not in st.session_state:
            st.session_state[key] = default
    if "orchestrator" not in st.session_state:
        try:
            st.session_state.orchestrator = ResearchOrchestrator()
        except Exception as exc:
            st.error("Could not initialize the research backend.")
            with st.expander("Technical details"):
                st.code(str(exc))
            st.stop()


def sidebar():
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-icon">✦</span><div><strong>Research Intelligence</strong><small>AGENTIC RESEARCH WORKSPACE</small></div></div>', unsafe_allow_html=True)
        st.caption("WORKSPACE")
        st.radio("Navigation", ["Research", "Documents", "History", "Analytics"], key="page", label_visibility="collapsed")
        st.divider()
        st.caption("SYSTEM")
        st.success("● Research engine ready", icon="✅")
        try:
            count = st.session_state.orchestrator.rag_system.get_document_count()
        except Exception:
            count = 0
        st.metric("Indexed documents", count)
        st.caption("Files and sessions are temporary on free hosting.")
        st.divider()
        st.caption("RECENT RESEARCH")
        try:
            recent = st.session_state.orchestrator.get_recent_sessions(4)
            for session in recent:
                st.caption("• " + str(session.query)[:62])
        except Exception:
            st.caption("No recent sessions available")
        st.markdown('<div class="sidebar-foot">Gemini · FAISS · Streamlit</div>', unsafe_allow_html=True)
    return st.session_state.page


def stage_cards(statuses, detail):
    cols = st.columns(4)
    for i, (name, col) in enumerate(zip(STAGES, cols)):
        state = statuses[i]
        symbol = {"pending": "○", "active": "◉", "completed": "✓", "error": "!"}.get(state, "○")
        with col:
            st.markdown(f'<div class="stage stage-{state}"><span class="stage-state">{symbol} {escape(state.upper())}</span><strong>{escape(name)}</strong><small>{escape(str(detail[i]))}</small></div>', unsafe_allow_html=True)


def research_page():
    header("RESEARCH WORKSPACE", "Ask a better question.", "Gather sources, verify claims, and generate evidence-backed research reports.")
    left, right = st.columns([3, 1], gap="large")
    with left:
        st.selectbox("Start from a research template", list(PRESETS), key="preset", on_change=apply_preset)
        st.text_area("Research question", key="research_query", height=155, placeholder="What would you like to investigate? Include the scope, comparisons, and sources you need.")
        a, b = st.columns(2)
        with a:
            web = st.toggle("Live web research", value=True, help="Uses Tavily or Serper when configured")
        with b:
            rag = st.toggle("Search uploaded PDFs", value=False, help="Uses your indexed document collection")
        start = st.button("✦ Start research", type="primary", use_container_width=True)
    with right:
        st.markdown('<div class="info-panel"><div class="eyebrow">HOW IT WORKS</div><h3>Four agents. One report.</h3><p>Research → verification → synthesis → evaluation, with an evidence audit and bounded retries.</p></div>', unsafe_allow_html=True)
        try:
            count = st.session_state.orchestrator.rag_system.get_document_count()
        except Exception:
            count = 0
        st.metric("Documents ready", count)
        if count == 0:
            st.caption("Upload PDFs on the Documents page to enable document-grounded research.")

    if start:
        query = st.session_state.research_query.strip()
        if not query:
            st.warning("Enter a research question to continue.")
        elif rag and not count and not web:
            st.warning("No documents are indexed. Upload a PDF or enable web research.")
        else:
            statuses = ["pending"] * 4
            details = ["Waiting"] * 4
            st.subheader("Research pipeline")
            stage_slot = st.empty()
            progress = st.progress(0, text="Preparing research...")
            with stage_slot.container():
                stage_cards(statuses, details)
            def callback(index, status, message):
                if not isinstance(index, int) or not 0 <= index < 4:
                    return
                statuses[index] = status
                details[index] = message or status.title()
                with stage_slot.container():
                    stage_cards(statuses, details)
                completed = sum(s == "completed" for s in statuses)
                progress.progress(min(95, completed * 22 + (5 if status == "active" else 0)), text=f"{STAGES[index]}: {message}")
            try:
                result = st.session_state.orchestrator.research(query=query, use_web_search=web, use_rag=rag, save_session=True, on_progress=callback)
                st.session_state.research_result = result
                st.session_state.current_session_id = result.get("session_id") if isinstance(result, dict) else None
                progress.progress(100, text="Research complete")
                st.rerun()
            except Exception as exc:
                st.error(friendly_error(exc))
                with st.expander("Technical error details"):
                    st.code(str(exc))
    if st.session_state.research_result:
        show_results(st.session_state.research_result)


def apply_preset():
    preset = st.session_state.get("preset", "Custom question")
    if PRESETS[preset]:
        st.session_state.research_query = PRESETS[preset]


def show_results(result):
    if not isinstance(result, dict):
        st.warning("The backend returned an unexpected result format.")
        return
    st.divider()
    st.markdown("### Research results")
    audit = result.get("evidence_audit") or {}
    claims = audit.get("claims") or []
    sources = result.get("sources") or []
    scores = result.get("quality_scores") or {}
    try:
        support = float(audit.get("supported_ratio", 0))
    except (TypeError, ValueError):
        support = 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Evidence support", f"{support:.0%}" if claims else "Not assessed")
    m2.metric("Claims reviewed", len(claims))
    m3.metric("Sources", len(sources))
    m4.metric("Latency", f"{float(result.get('latency_seconds') or 0):.1f}s")
    if audit.get("warning"):
        st.warning(str(audit["warning"]))
    report_tab, citation_tab, evidence_tab, quality_tab = st.tabs(["📄 Report", "🔗 Citations", "🛡️ Evidence audit", "📊 Quality"])
    with report_tab:
        if result.get("summary"):
            st.info(str(result["summary"]))
        st.markdown(str(result.get("report") or "No report was generated."))
    with citation_tab:
        citations = result.get("citations") or []
        if not citations:
            st.info("No citations were returned for this research run.")
        for i, citation in enumerate(citations, 1):
            st.markdown(f"**{i}.** {escape(str(citation))}")
        with st.expander("Retrieved sources and passages"):
            for i, source in enumerate(sources, 1):
                if isinstance(source, dict):
                    name = source.get("title") or source.get("source") or f"Source {i}"
                    st.markdown(f"**{escape(str(name))}**")
                    st.caption(f"Chunk: {source.get('chunk_id', '—')} · Similarity: {source.get('similarity_score', 'N/A')}")
                    st.text(str(source.get("content") or source.get("snippet") or "")[:900])
                else:
                    st.write(source)
    with evidence_tab:
        st.caption("These classifications are LLM judgments against supplied passages, not independently proven facts.")
        if not claims:
            st.info("No claim-level audit is available for this result.")
        for i, claim in enumerate(claims, 1):
            if not isinstance(claim, dict):
                continue
            label = str(claim.get("status") or "unknown").replace("_", " ").title()
            with st.expander(f"{i}. {label} · {str(claim.get('claim', ''))[:95]}"):
                st.write(claim.get("claim", ""))
                st.caption("Evidence IDs: " + str(claim.get("evidence_ids", [])))
                st.write(claim.get("rationale", "No rationale provided."))
    with quality_tab:
        st.caption("Quality scores are generated by the Evaluator Agent; they are not external benchmark results.")
        if scores:
            for name, value in scores.items():
                try:
                    score = float(value)
                    st.markdown(f"**{str(name).replace('_', ' ').title()}** — {score:.1f}/10")
                    st.progress(max(0.0, min(score / 10, 1.0)))
                except (TypeError, ValueError):
                    st.write(name, value)
        else:
            st.info("No evaluation scores available.")
        st.metric("Research retries", result.get("retry_count", 0))
    st.markdown("### Export")
    c1, c2, c3 = st.columns(3)
    c1.download_button("↓ Report (.md)", f"# Research Report\n\n**Query:** {result.get('query', '')}\n\n{result.get('report', '')}", "research_report.md", "text/markdown", use_container_width=True)
    try:
        manager = CitationManager()
        manager.citations = result.get("citations") or []
        reference_text = manager.generate_reference_list("apa")
    except Exception:
        reference_text = "\n".join(str(x) for x in result.get("citations") or [])
    c2.download_button("↓ Citations (.txt)", reference_text, "citations.txt", "text/plain", use_container_width=True)
    c3.download_button("↓ Research data (.json)", json.dumps(result, indent=2, default=str), "research_data.json", "application/json", use_container_width=True)


def documents_page():
    header("KNOWLEDGE LIBRARY", "Your research sources.", "Upload PDFs and build a temporary semantic-search collection for your research agents.")
    st.info("Demo storage is temporary. Avoid uploading confidential or sensitive documents.")
    docs, metadata = render_document_upload()
    if docs:
        if st.button("Index documents for research", type="primary", use_container_width=True):
            with st.status("Extracting text and generating embeddings...", expanded=True) as status:
                try:
                    st.session_state.orchestrator.load_documents(docs, metadata)
                    st.session_state.documents_loaded = True
                    status.update(label="Documents indexed successfully", state="complete")
                    st.success(f"Indexed {len(docs)} document(s). You can now use Document Search.")
                except Exception as exc:
                    status.update(label="Document indexing failed", state="error")
                    st.error(friendly_error(exc))
                    with st.expander("Technical details"):
                        st.code(str(exc))
    st.divider()
    st.subheader("Knowledge base status")
    try:
        count = st.session_state.orchestrator.rag_system.get_document_count()
    except Exception:
        count = 0
    a, b = st.columns(2)
    a.metric("Indexed documents", count)
    b.metric("Search status", "Ready" if count else "Awaiting documents")


def history_page():
    header("SESSION HISTORY", "Continue your research.", "Review or delete locally saved research sessions.")
    sessions = st.session_state.orchestrator.get_all_sessions()
    if not sessions:
        st.info("No sessions yet. Run a research question to get started.")
        return
    st.metric("Saved sessions", len(sessions))
    filter_text = st.text_input("Filter by research question", placeholder="Search sessions...")
    filtered = [s for s in sessions if filter_text.lower() in str(s.query).lower()]
    if not filtered:
        st.info("No sessions match that search.")
        return
    render_session_history(filtered)
    options = {f"{str(s.query)[:75]} · {s.id}": s.id for s in filtered}
    selected = st.selectbox("Manage session", list(options))
    if selected:
        session_id = options[selected]
        a, b = st.columns(2)
        if a.button("Load selected report", type="primary", use_container_width=True):
            session = st.session_state.orchestrator.get_session(session_id)
            if session:
                st.session_state.research_result = {"query": session.query, "report": session.report, "quality_scores": session.quality_scores, "citations": session.citations}
                st.session_state.current_session_id = session.id
                st.session_state.research_query = session.query
                st.session_state.page = "Research"
                st.rerun()
        if b.button("Delete selected session", use_container_width=True):
            st.session_state.orchestrator.memory_manager.delete_session(session_id)
            st.rerun()


def analytics_page():
    header("RESEARCH ANALYTICS", "Understand your research.", "Inspect real metrics from the current run; no fabricated benchmark data.")
    result = st.session_state.research_result
    if not isinstance(result, dict):
        st.info("Run a research query first to see quality and reliability metrics here.")
        return
    show_results(result)
    st.caption("For scientifically valid accuracy metrics, run a labeled benchmark and compare against a single-agent baseline.")


def main():
    init_state()
    page = sidebar()
    try:
        {"Research": research_page, "Documents": documents_page, "History": history_page, "Analytics": analytics_page}[page]()
    except Exception as exc:
        st.error("Unable to render this page.")
        with st.expander("Technical details"):
            st.code(str(exc))


if __name__ == "__main__":
    main()
