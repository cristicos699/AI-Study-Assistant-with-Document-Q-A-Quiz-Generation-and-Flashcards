from src.study_engine import get_study_engine


def generate_summary(text: str, max_key_ideas: int = 4) -> dict:
    """
    Generate a structured summary using the active local study engine.
    """
    engine = get_study_engine(mode="local")
    analysis = engine.analyze_text(text)
    return engine.generate_summary(analysis, max_key_ideas=max_key_ideas)
