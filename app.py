
"""CampusSage AI - Private Local Academic Knowledge Assistant."""

import time
import tempfile
from pathlib import Path

import streamlit as st

from src.document_processor import extract_pdf
from src.rag_pipeline import CampusSageRAG


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "data" / "raw" / "dbatu_ai_ds_syllabus.pdf"


st.set_page_config(
    page_title="CampusSage AI",
    page_icon="🎓",
    layout="wide",
)


st.markdown("""
<style>
.main-title {
    font-size: 2.3rem;
    font-weight: 750;
    margin-bottom: 0;
}
.subtitle {
    color: #8b929d;
    margin-top: 5px;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)


def initialize_state():
    defaults = {
        "pipeline": None,
        "document_name": None,
        "document_stats": None,
        "messages": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def process_document(pdf_bytes, filename):
    """Extract PDF text and build the local retrieval index."""

    with tempfile.TemporaryDirectory() as temp_dir:
        pdf_path = Path(temp_dir) / Path(filename).name
        pdf_path.write_bytes(pdf_bytes)
        extracted = extract_pdf(pdf_path)

    if extracted["extraction"]["pages_with_text"] == 0:
        raise ValueError(
            "No extractable text found. This PDF may require OCR."
        )

    pipeline = CampusSageRAG()
    index_stats = pipeline.build_index(extracted["pages"])

    stats = {
        **extracted["extraction"],
        **index_stats,
        "total_pages": extracted["document"]["total_pages"],
    }

    return pipeline, stats


initialize_state()

st.markdown(
    '<div class="main-title">🎓 CampusSage AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Your private, on-device academic knowledge assistant.'
    '</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("📚 Document")
    st.caption("Upload a syllabus or use the default DBATU syllabus.")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
    )

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
    elif DEFAULT_PDF.exists():
        pdf_bytes = DEFAULT_PDF.read_bytes()
        filename = DEFAULT_PDF.name
        st.info("Default DBATU syllabus selected.")
    else:
        pdf_bytes = None
        filename = None
        st.warning("Please upload a PDF document.")

    if st.button(
        "⚡ Process Document",
        type="primary",
        use_container_width=True,
        disabled=pdf_bytes is None,
    ):
        try:
            with st.spinner(
                "Extracting document and building semantic index..."
            ):
                start = time.perf_counter()

                pipeline, stats = process_document(
                    pdf_bytes,
                    filename,
                )

                elapsed = time.perf_counter() - start

                st.session_state.pipeline = pipeline
                st.session_state.document_name = filename
                st.session_state.document_stats = stats
                st.session_state.messages = []

            st.success(f"Document processed in {elapsed:.2f} seconds.")

        except Exception as exc:
            st.error(f"Document processing failed: {exc}")

    if st.session_state.document_stats:
        stats = st.session_state.document_stats

        st.divider()
        st.subheader("Document statistics")

        st.metric("Total pages", stats["total_pages"])
        st.metric("Pages with text", stats["pages_with_text"])
        st.metric("Searchable chunks", stats["chunks"])

        st.caption(f"Document: {st.session_state.document_name}")

    st.divider()
    st.subheader("Local AI stack")
    st.caption("LLM: Qwen2.5 1.5B")
    st.caption("Embeddings: all-MiniLM-L6-v2")
    st.caption("Vector database: FAISS CPU")
    st.caption("Inference: Ollama on this device")


if st.session_state.pipeline is None:
    st.info(
        "👈 Select a PDF document and click **Process Document** "
        "to start using CampusSage AI."
    )

    st.subheader("Your private academic assistant")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📖 Understand")
        st.write("Extract academic information from PDF documents.")

    with col2:
        st.subheader("🔍 Retrieve")
        st.write("Find relevant passages using semantic search.")

    with col3:
        st.subheader("💡 Answer")
        st.write("Generate grounded answers with page references.")

else:
    st.subheader("💬 Ask your academic document")

    st.caption(
        "Ask questions about the uploaded document. "
        "Answers are generated locally."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View supporting passages"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**Page {source['page_number']}** "
                            f"· Similarity: {source['similarity']:.3f}"
                        )
                        st.write(source["text"])

    question = st.chat_input(
        "Ask something about your syllabus..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and generating answer..."):
                    start = time.perf_counter()

                    result = st.session_state.pipeline.answer_question(
                        question
                    )

                    elapsed = time.perf_counter() - start

                st.markdown(result["answer"])

                if result.get("sources"):
                    with st.expander("View supporting passages"):
                        for source in result["sources"]:
                            st.markdown(
                                f"**Page {source['page_number']}** "
                                f"· Similarity: {source['similarity']:.3f}"
                            )
                            st.write(source["text"])

                st.caption(f"Response time: {elapsed:.2f} seconds")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                })

            except Exception as exc:
                error_message = f"Unable to generate answer: {exc}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                })
