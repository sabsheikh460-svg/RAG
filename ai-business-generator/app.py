from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from crew import CrewRateLimitError, run_crew
from rag.ingest import ingest_documents
from rag.retriever import get_rag_context


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
HISTORY_FILE = OUTPUT_DIR / "history.jsonl"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def list_knowledge_files() -> list[Path]:
    ensure_dirs()
    allowed = {".pdf", ".txt", ".md"}
    return sorted(
        [
            p
            for p in DATA_DIR.glob("**/*")
            if p.is_file() and p.name.lower() != "readme.md" and p.suffix.lower() in allowed
        ],
        key=lambda x: x.name.lower(),
    )


def save_uploaded_files(files) -> int:
    ensure_dirs()
    count = 0
    for file in files or []:
        target = DATA_DIR / file.name
        target.write_bytes(file.read())
        count += 1
    return count


def save_report(niche: str, report: str) -> Path:
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_niche = "_".join(niche.lower().split())[:40] or "report"
    report_path = OUTPUT_DIR / f"startup_report_{safe_niche}_{timestamp}.md"
    report_path.write_text(report, encoding="utf-8")

    record = {
        "timestamp": timestamp,
        "niche": niche,
        "report_file": str(report_path),
        "preview": report[:220],
    }
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return report_path


def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    items = []
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(reversed(items))


def render_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.5rem; max-width: 1200px;}
        .hero {
            background: linear-gradient(120deg, #12263a 0%, #2f4858 55%, #386641 100%);
            color: white;
            padding: 1.2rem 1.4rem;
            border-radius: 14px;
            margin-bottom: 1rem;
        }
        .soft-card {
            border: 1px solid #d9e2ec;
            border-radius: 12px;
            padding: 0.9rem;
            background: #f8fbff;
        }
        .stTabs [data-baseweb="tab-list"] {gap: 0.4rem;}
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.4rem 0.9rem;
            border: 1px solid #d9e2ec;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AI Business Idea Generator", page_icon="🚀", layout="wide")
    render_styles()
    ensure_dirs()

    if "latest_report" not in st.session_state:
        st.session_state.latest_report = ""
    if "latest_file" not in st.session_state:
        st.session_state.latest_file = ""

    st.markdown(
        """
        <div class="hero">
          <h2 style="margin:0">AI Business Idea Generator</h2>
          <p style="margin:0.35rem 0 0 0; opacity:0.95">Agentic AI + RAG + CrewAI workspace for startup intelligence and launch plans.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Control Panel")
        niche = st.text_input(
            "Business niche",
            value="fintech",
            help="Examples: AI healthcare, ecommerce logistics, climate fintech",
        )
        quick_pick = st.selectbox(
            "Quick templates",
            ["Custom", "AI healthcare", "fintech", "ecommerce", "edtech", "proptech", "legaltech"],
            index=0,
        )
        if quick_pick != "Custom":
            niche = quick_pick

        st.markdown("---")
        show_rag_preview = st.toggle("Preview RAG context before run", value=True)
        auto_ingest = st.toggle("Auto ingest after upload", value=True)

        st.markdown("---")
        st.caption("Environment")
        has_env = (BASE_DIR / ".env").exists()
        st.write(f".env loaded: {'Yes' if has_env else 'No'}")

    files = list_knowledge_files()
    col1, col2, col3 = st.columns(3)
    col1.metric("Knowledge Files", len(files))
    col2.metric("Reports Saved", len(load_history()))
    col3.metric("Output Folder", 1 if OUTPUT_DIR.exists() else 0)

    tab_run, tab_data, tab_history = st.tabs(["Generator", "Knowledge Base", "Report History"])

    with tab_data:
        st.subheader("Knowledge Base Manager")
        st.markdown('<div class="soft-card">Upload business docs, then ingest into Chroma for retrieval.</div>', unsafe_allow_html=True)

        upload_files = st.file_uploader(
            "Upload PDF/TXT/MD files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="kb_uploader",
        )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Save Uploads", use_container_width=True):
                saved = save_uploaded_files(upload_files)
                st.success(f"Saved {saved} file(s) to data folder.")
                if auto_ingest and saved > 0:
                    with st.spinner("Ingesting documents..."):
                        chunks = ingest_documents()
                    st.success(f"Ingestion complete. Indexed chunks: {chunks}")

        with c2:
            if st.button("Run Ingestion", use_container_width=True):
                with st.spinner("Ingesting documents..."):
                    chunks = ingest_documents()
                st.success(f"Ingestion complete. Indexed chunks: {chunks}")

        st.markdown("### Current Knowledge Files")
        current_files = list_knowledge_files()
        if not current_files:
            st.info("No knowledge files found. Upload files to build RAG context.")
        else:
            for p in current_files:
                st.write(f"- {p.name}")

    with tab_run:
        st.subheader("Startup Report Generator")

        if show_rag_preview:
            with st.expander("RAG Preview", expanded=False):
                preview = get_rag_context(f"market opportunities for {niche}")
                st.code(preview[:1400] if preview else "No context", language="markdown")

        if st.button("Generate Startup Report", type="primary", use_container_width=True):
            if not niche.strip():
                st.error("Please enter a niche before running.")
            else:
                try:
                    with st.status("Running multi-agent workflow...", expanded=True) as status:
                        st.write("Initializing CrewAI agents...")
                        report = run_crew(niche=niche.strip(), max_retries=4)
                        status.update(label="Report generation completed", state="complete")

                    st.session_state.latest_report = str(report)
                    saved_path = save_report(niche=niche.strip(), report=str(report))
                    st.session_state.latest_file = str(saved_path)
                except CrewRateLimitError as e:
                    st.warning(str(e))
                    st.info("Tip: wait a few seconds, then click Generate again. You can also upgrade Groq tier for higher TPM.")
                except Exception as e:
                    st.error(f"Generation failed: {e}")

        if st.session_state.latest_report:
            st.markdown("### Final Startup Report")
            st.markdown(st.session_state.latest_report)

            report_bytes = st.session_state.latest_report.encode("utf-8")
            st.download_button(
                "Download Report (.md)",
                data=report_bytes,
                file_name=Path(st.session_state.latest_file).name if st.session_state.latest_file else "startup_report.md",
                mime="text/markdown",
            )

    with tab_history:
        st.subheader("Previous Reports")
        history = load_history()
        if not history:
            st.info("No saved reports yet.")
        else:
            for row in history:
                label = f"{row.get('timestamp', '')} | {row.get('niche', '')}"
                with st.expander(label):
                    st.caption(row.get("report_file", ""))
                    st.write(row.get("preview", ""))
                    path = Path(row.get("report_file", ""))
                    if path.exists():
                        st.download_button(
                            f"Download {path.name}",
                            data=path.read_bytes(),
                            file_name=path.name,
                            mime="text/markdown",
                            key=f"dl_{path.name}_{row.get('timestamp', '')}",
                        )


if __name__ == "__main__":
    main()