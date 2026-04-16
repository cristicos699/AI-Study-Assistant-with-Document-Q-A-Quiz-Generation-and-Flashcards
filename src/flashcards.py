from src.study_engine import get_study_engine


def generate_flashcards(text: str, max_cards: int = 6) -> list[dict]:
    """
    Generate revision flashcards using the active study engine.
    """
    engine = get_study_engine(mode="local")
    analysis = engine.analyze_text(text)
    return engine.generate_flashcards(analysis, max_cards=max_cards)
