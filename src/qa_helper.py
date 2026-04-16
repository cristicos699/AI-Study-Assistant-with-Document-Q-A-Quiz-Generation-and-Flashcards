from src.study_engine import get_study_engine


def answer_question(question: str, text_or_analysis) -> dict:
    """
    Answer questions using the active local study engine.
    """
    engine = get_study_engine(mode="local")

    if isinstance(text_or_analysis, dict):
        analysis = text_or_analysis
    elif isinstance(text_or_analysis, list):
        analysis = engine.analyze_text("\n\n".join(text_or_analysis))
    else:
        analysis = engine.analyze_text(str(text_or_analysis))

    return engine.answer_question(question, analysis)
