from src.study_engine import get_study_engine


def generate_quiz_questions(text: str, num_questions: int = 5) -> dict:
    """
    Generate local quiz questions using the active study engine.
    """
    engine = get_study_engine(mode="local")
    analysis = engine.analyze_text(text)
    return engine.generate_quiz_questions(analysis, num_questions=num_questions)
