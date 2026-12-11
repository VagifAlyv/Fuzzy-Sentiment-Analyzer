"""
Fuzzy Sentiment Analyzer

Sentiment analysis that uses a fuzzy logic system to decide, with support for
sarcasm, negation, intensifiers, emoji and neutral phrases.

    from fuzzy_sentiment import SentimentAnalyzer

    analyzer = SentimentAnalyzer()
    result = analyzer.analyze_sentiment("This product is absolutely amazing!")
    print(result["sentiment"], result["confidence"])
"""

from .analyzer import SentimentAnalyzer
from .settings import Settings
from .fuzzy_logic import (
    Defuzzifier,
    Fuzzifier,
    FuzzyKnowledgeBase,
    FuzzyRule,
    FuzzyVariable,
    InferenceEngine,
    Trapezoid,
    Triangle,
    run_fuzzy_system,
)
from .rules import build_knowledge_base

# The old version of this project called the class FuzzySentimentAnalyzer.
FuzzySentimentAnalyzer = SentimentAnalyzer

__version__ = "2.0.0"
