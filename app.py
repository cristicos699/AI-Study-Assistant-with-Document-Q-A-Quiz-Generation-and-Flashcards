from pathlib import Path

import streamlit as st

from src.document_loader import load_document, save_uploaded_file
from src.study_engine import create_study_engine


UPLOAD_DIR = Path(__file__).parent / "uploads"


st.set_page_config(
    page_title="AI Study Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    """
    Add light visual polish while staying within standard Streamlit components.
    """
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }
            .hero-card {
                padding: 1.4rem 1.5rem;
                border: 1px solid #d9e2ec;
                border-radius: 18px;
                background: linear-gradient(135deg, #f7fbff 0%, #eef6ff 100%);
                margin-bottom: 1rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1 style="margin-bottom: 0.4rem;">AI Study Assistant</h1>
            <p style="margin-bottom: 0.2rem;">
                Upload class notes or study documents in <code>.txt</code> or <code>.pdf</code> format,
                then turn them into a structured summary, revision flashcards, practice quiz questions,
                and document-grounded Q&amp;A.
            </p>
            <p style="margin-bottom: 0;">
                This second version stays fully local and beginner-friendly, while using cleaner text
                processing and stronger study logic than the first draft.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    st.sidebar.header("Study Controls")
    mode_label = st.sidebar.radio(
        "Study Mode",
        ["Local Mode", "AI-Powered Mode"],
        help="AI-Powered Mode uses an optional API key. If it is not configured, the app falls back to Local Mode.",
    )
    preview_length = st.sidebar.slider("Preview characters", 800, 5000, 1800, step=200)
    summary_ideas = st.sidebar.slider("Key ideas in summary", 3, 6, 4)
    quiz_count = st.sidebar.slider("Questions per style", 3, 6, 4)
    flashcard_count = st.sidebar.slider("Flashcards", 4, 10, 6)
    api_key = ""
    ai_model = "gpt-4.1-mini"

    if mode_label == "AI-Powered Mode":
        api_key = st.sidebar.text_input(
            "OpenAI API Key",
            type="password",
            help="Optional: paste a key here or set the OPENAI_API_KEY environment variable.",
        )
        ai_model = st.sidebar.text_input(
            "AI Model",
            value="gpt-4.1-mini",
            help="This is only used when AI-Powered Mode is active.",
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("How This Version Works")
    st.sidebar.write("Text is cleaned, trimmed for safety, split into logical chunks, and analyzed into study concepts.")
    st.sidebar.write("Local Mode always works as the fallback. AI-Powered Mode activates only when it is configured.")
    st.sidebar.info(
        "The study engine layer separates local processing from optional AI-backed generation, which makes the project more realistic and extensible."
    )

    return {
        "preferred_mode": "ai" if mode_label == "AI-Powered Mode" else "local",
        "mode_label": mode_label,
        "preview_length": preview_length,
        "summary_ideas": summary_ideas,
        "quiz_count": quiz_count,
        "flashcard_count": flashcard_count,
        "api_key": api_key,
        "ai_model": ai_model,
    }


def render_document_overview(
    document: dict,
    analysis: dict,
    file_name: str,
    preview_length: int,
    requested_mode: str,
    active_mode: str,
) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("File", file_name)
    col2.metric("Words", document["word_count"])
    col3.metric("Chunks", document["chunk_count"])
    col4.metric("Mode", active_mode.title())

    if document["was_truncated"]:
        st.info(
            "This document was trimmed to keep processing responsive on a normal laptop. "
            "The app is using the first portion of the cleaned text for this local version."
        )

    overview_col, preview_col = st.columns([1, 1.35])

    with overview_col:
        st.markdown("### Document Processing")
        st.markdown(
            f"""
            - Cleaned extracted text for more stable results
            - Limited processing to **{document["char_count"]} characters**
            - Split content into **{document["chunk_count"]} logical chunks**
            - Extracted **{len(analysis["facts"])} local study facts** for grounding
            - Requested mode: **{requested_mode.title()}**
            - Active mode: **{active_mode.title()}**
            - Stored the uploaded file locally in the `uploads/` folder
            """
        )

        if document["chunks"]:
            with st.expander("Chunk Preview"):
                for index, chunk in enumerate(document["chunks"][:3], start=1):
                    st.markdown(f"**Chunk {index}**")
                    st.write(chunk)

    with preview_col:
        st.markdown("### Cleaned Text Preview")
        st.text_area(
            "Preview",
            value=document["text"][:preview_length],
            height=320,
            disabled=True,
            label_visibility="collapsed",
        )


def render_summary_tab(summary_data: dict) -> None:
    left_col, right_col = st.columns([1.35, 1])

    with left_col:
        st.markdown("### Study Summary")
        st.info(summary_data["overview"])

        st.markdown("### Key Ideas")
        for index, idea in enumerate(summary_data["key_ideas"], start=1):
            st.markdown(f"{index}. {idea}")

    with right_col:
        st.markdown("### Key Topics")
        if summary_data["key_topics"]:
            st.markdown(" ".join(f"`{topic}`" for topic in summary_data["key_topics"]))
        else:
            st.write("No clear key topics were detected.")

        st.markdown("### Study Takeaways")
        for takeaway in summary_data["study_takeaways"]:
            st.markdown(f"- {takeaway}")


def render_quiz_tab(quiz_data: dict) -> None:
    short_tab, mcq_tab = st.tabs(["Short Answer", "Multiple Choice"])

    with short_tab:
        if not quiz_data["short_answer"]:
            st.info("Not enough structured content was found to build short-answer questions.")
        else:
            for index, item in enumerate(quiz_data["short_answer"], start=1):
                with st.expander(f"Short Answer {index}"):
                    st.markdown(item["question"])
                    st.caption("Suggested answer")
                    st.write(item["answer"])
                    st.caption("Document support")
                    st.write(item["support"])

    with mcq_tab:
        if not quiz_data["multiple_choice"]:
            st.info("Not enough structured content was found to build multiple-choice questions.")
        else:
            for index, item in enumerate(quiz_data["multiple_choice"], start=1):
                st.markdown(f"**Multiple Choice {index}**")
                st.write(item["question"])
                selected = st.radio(
                    f"Choose an answer for question {index}",
                    item["options"],
                    key=f"mcq-selection-{index}",
                    index=None,
                    label_visibility="collapsed",
                )

                if selected is None:
                    st.caption("Select an option to check your answer.")
                elif selected == item["answer"]:
                    st.success("Correct")
                else:
                    st.warning("Not quite. Review the supported answer below.")

                with st.expander("Show explanation"):
                    st.write(f"Correct answer: {item['answer']}")
                    st.caption("Document support")
                    st.write(item["support"])


def render_flashcards_tab(cards: list[dict]) -> None:
    if not cards:
        st.info("Not enough structured content was found to build flashcards.")
        return

    columns = st.columns(2)
    for index, card in enumerate(cards):
        with columns[index % 2]:
            with st.expander(f"Flashcard {index + 1}: {card['focus_term']}"):
                st.markdown("**Question**")
                st.write(card["front"])
                st.markdown("**Answer**")
                st.write(card["back"])
                st.caption("Document support")
                st.write(card["evidence"])


def render_qa_tab(engine, fallback_engine, analysis: dict, active_mode: str) -> None:
    st.markdown(
        "Ask a question about the uploaded notes. The assistant will answer only if the document "
        "contains enough direct support."
    )
    user_question = st.text_input(
        "Question",
        placeholder="Example: What are the main stages of cellular respiration?",
    )

    if st.button("Find answer in notes", use_container_width=True):
        used_mode = active_mode
        try:
            result = engine.answer_question(user_question, analysis)
        except Exception as exc:
            result = fallback_engine.answer_question(user_question, analysis)
            used_mode = "local"
            st.warning(
                f"AI Q&A could not complete, so Local Mode answered instead. Details: {exc}"
            )

        if result["supported"]:
            st.success("Answer found in the uploaded document")
            st.write(result["answer"])
        else:
            st.warning(result["answer"])

        st.caption(f"Answered using {used_mode.title()} Mode")

        if result["matched_terms"]:
            st.caption("Matched terms: " + ", ".join(result["matched_terms"]))

        if result["evidence"]:
            st.markdown("### Supporting Evidence")
            for sentence in result["evidence"]:
                st.markdown(f"- {sentence}")


def main() -> None:
    inject_styles()
    render_header()
    sidebar_settings = render_sidebar()
    engine_selection = create_study_engine(
        preferred_mode=sidebar_settings["preferred_mode"],
        api_key=sidebar_settings["api_key"],
        model=sidebar_settings["ai_model"],
    )
    engine = engine_selection["engine"]
    local_engine = engine_selection["local_engine"]

    if engine_selection["active_mode"] == "ai":
        st.success(engine_selection["message"])
    elif engine_selection["requested_mode"] == "ai":
        st.warning(engine_selection["message"])
    else:
        st.info(engine_selection["message"])

    uploaded_file = st.file_uploader(
        "Upload study material",
        type=["txt", "pdf"],
        help="Supported formats: .txt and .pdf",
    )

    if not uploaded_file:
        st.warning("Upload a study file to start the study workflow.")
        return

    saved_path = save_uploaded_file(uploaded_file, UPLOAD_DIR)
    document = load_document(saved_path)

    if not document["text"].strip():
        st.error("The file was uploaded, but no readable text could be extracted.")
        return

    analysis = local_engine.analyze_text(document["text"])

    try:
        summary_data = engine.generate_summary(
            analysis, max_key_ideas=sidebar_settings["summary_ideas"]
        )
    except Exception as exc:
        summary_data = local_engine.generate_summary(
            analysis, max_key_ideas=sidebar_settings["summary_ideas"]
        )
        st.warning(f"Summary generation fell back to Local Mode. Details: {exc}")

    try:
        quiz_data = engine.generate_quiz_questions(
            analysis, num_questions=sidebar_settings["quiz_count"]
        )
    except Exception as exc:
        quiz_data = local_engine.generate_quiz_questions(
            analysis, num_questions=sidebar_settings["quiz_count"]
        )
        st.warning(f"Quiz generation fell back to Local Mode. Details: {exc}")

    try:
        flashcards = engine.generate_flashcards(
            analysis, max_cards=sidebar_settings["flashcard_count"]
        )
    except Exception as exc:
        flashcards = local_engine.generate_flashcards(
            analysis, max_cards=sidebar_settings["flashcard_count"]
        )
        st.warning(f"Flashcard generation fell back to Local Mode. Details: {exc}")

    render_document_overview(
        document,
        analysis,
        uploaded_file.name,
        sidebar_settings["preview_length"],
        requested_mode=engine_selection["requested_mode"],
        active_mode=engine_selection["active_mode"],
    )

    summary_tab, quiz_tab, flashcards_tab, qa_tab = st.tabs(
        ["Summary", "Quiz", "Flashcards", "Q&A"]
    )

    with summary_tab:
        render_summary_tab(summary_data)

    with quiz_tab:
        render_quiz_tab(quiz_data)

    with flashcards_tab:
        render_flashcards_tab(flashcards)

    with qa_tab:
        render_qa_tab(
            engine,
            local_engine,
            analysis,
            active_mode=engine_selection["active_mode"],
        )


if __name__ == "__main__":
    main()
