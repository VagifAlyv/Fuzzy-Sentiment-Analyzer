"""
The fuzzy variables and rules for sentiment analysis.

INPUTS (numbers measured from the text):
    polarity    -1 to 1   how positive or negative the words are
    sarcasm      0 to 1   how many sarcasm clues were found
    mixedness    0 to 1   how evenly positive and negative words are balanced
    neutrality   0 to 1   how strongly the text uses neutral phrases ("meh")
    evidence     0 to 1   how much sentiment the text contains at all

OUTPUTS (what the fuzzy system decides):
    sentiment   -1 to 1   the final sentiment score
    certainty    0 to 1   how confident we are in that sentiment
"""

from .fuzzy_logic import FuzzyKnowledgeBase, FuzzyRule, FuzzyVariable, Trapezoid, Triangle

# Handy groups of terms, used in several rules.
WEAK = ["slightly_negative", "neutral", "slightly_positive"]


def seven_level_scale(name):
    """A -1..1 variable with seven terms, from very_negative to very_positive."""
    return FuzzyVariable(name, -1.0, 1.0, {
        "very_negative":     Trapezoid(-1.0, -1.0, -0.75, -0.55),
        "negative":          Triangle(-0.75, -0.5, -0.25),
        "slightly_negative": Triangle(-0.45, -0.2, 0.0),
        "neutral":           Triangle(-0.2, 0.0, 0.2),
        "slightly_positive": Triangle(0.0, 0.2, 0.45),
        "positive":          Triangle(0.25, 0.5, 0.75),
        "very_positive":     Trapezoid(0.55, 0.75, 1.0, 1.0),
    })


def low_medium_high(name):
    """A 0..1 variable with the terms low, medium and high."""
    return FuzzyVariable(name, 0.0, 1.0, {
        "low":    Trapezoid(0.0, 0.0, 0.2, 0.45),
        "medium": Triangle(0.25, 0.5, 0.75),
        "high":   Trapezoid(0.55, 0.8, 1.0, 1.0),
    })


def make_variables():
    polarity = seven_level_scale("polarity")
    sarcasm = low_medium_high("sarcasm")

    mixedness = FuzzyVariable("mixedness", 0.0, 1.0, {
        "low":  Trapezoid(0.0, 0.0, 0.3, 0.6),
        "high": Trapezoid(0.4, 0.7, 1.0, 1.0),
    })
    neutrality = FuzzyVariable("neutrality", 0.0, 1.0, {
        "absent":  Trapezoid(0.0, 0.0, 0.2, 0.5),
        "present": Trapezoid(0.3, 0.7, 1.0, 1.0),
    })
    evidence = FuzzyVariable("evidence", 0.0, 1.0, {
        "weak":     Trapezoid(0.0, 0.0, 0.15, 0.4),
        "moderate": Triangle(0.2, 0.45, 0.7),
        "strong":   Trapezoid(0.5, 0.75, 1.0, 1.0),
    })

    sentiment = seven_level_scale("sentiment")
    certainty = low_medium_high("certainty")

    inputs = [polarity, sarcasm, mixedness, neutrality, evidence]
    outputs = [sentiment, certainty]
    return inputs, outputs


def make_sentiment_rules():
    """Rules that decide the sentiment."""
    rules = []

    # Negative words are taken at face value (sarcasm rarely flips criticism).
    rules.append(FuzzyRule({"polarity": ["very_negative"]}, "sentiment", "very_negative",
                           "strong negative wording"))
    rules.append(FuzzyRule({"polarity": ["negative"]}, "sentiment", "negative",
                           "negative wording"))
    rules.append(FuzzyRule({"polarity": ["slightly_negative"]}, "sentiment", "slightly_negative",
                           "mild negative wording"))

    # Neutral words.
    rules.append(FuzzyRule({"polarity": ["neutral"], "sarcasm": ["low", "medium"]}, "sentiment", "neutral",
                           "no clear polarity"))
    rules.append(FuzzyRule({"polarity": ["neutral"], "sarcasm": ["high"]}, "sentiment", "slightly_negative",
                           "sarcastic tone with no clear polarity"))

    # Positive words, said sincerely.
    rules.append(FuzzyRule({"polarity": ["slightly_positive"], "sarcasm": ["low"]}, "sentiment",
                           "slightly_positive", "mild positive wording"))
    rules.append(FuzzyRule({"polarity": ["positive"], "sarcasm": ["low"]}, "sentiment", "positive",
                           "positive wording"))
    rules.append(FuzzyRule({"polarity": ["very_positive"], "sarcasm": ["low"]}, "sentiment", "very_positive",
                           "strong positive wording"))

    # Positive words with SOME sarcasm clues: unclear, so we move toward neutral.
    rules.append(FuzzyRule({"polarity": ["slightly_positive", "positive"], "sarcasm": ["medium"]},
                           "sentiment", "neutral", "praise undercut by possible sarcasm"))
    rules.append(FuzzyRule({"polarity": ["very_positive"], "sarcasm": ["medium"]},
                           "sentiment", "slightly_positive", "strong praise with possible sarcasm"))

    # Positive words with STRONG sarcasm clues: the praise is really criticism.
    rules.append(FuzzyRule({"polarity": ["slightly_positive"], "sarcasm": ["high"]},
                           "sentiment", "slightly_negative", "sarcastic mild praise"))
    rules.append(FuzzyRule({"polarity": ["positive", "very_positive"], "sarcasm": ["high"]},
                           "sentiment", "negative", "sarcastic praise"))

    # Neutral phrases ("meh", "neither good nor bad") pull weak signals to neutral.
    rules.append(FuzzyRule({"neutrality": ["present"], "polarity": WEAK},
                           "sentiment", "neutral", "explicitly neutral phrasing"))

    # Mixed texts ("great camera, terrible battery").
    rules.append(FuzzyRule({"mixedness": ["high"], "polarity": WEAK, "sarcasm": ["low", "medium"]},
                           "sentiment", "neutral", "balanced mixed wording", weight=0.7))
    rules.append(FuzzyRule({"mixedness": ["high"], "polarity": ["very_positive"]},
                           "sentiment", "positive", "strong praise tempered by criticism", weight=0.8))
    rules.append(FuzzyRule({"mixedness": ["high"], "polarity": ["very_negative"]},
                           "sentiment", "negative", "strong criticism tempered by praise", weight=0.8))

    # Positive words next to negative content PLUS sarcasm clues: classic sarcasm.
    rules.append(FuzzyRule({"mixedness": ["high"], "sarcasm": ["high"]},
                           "sentiment", "negative", "sarcastic contrast"))
    return rules


def make_certainty_rules():
    """Rules that decide how confident we are."""
    rules = []
    rules.append(FuzzyRule({"evidence": ["strong"], "mixedness": ["low"], "sarcasm": ["low"]},
                           "certainty", "high", "plenty of consistent, sincere evidence"))
    rules.append(FuzzyRule({"evidence": ["moderate"], "mixedness": ["low"], "sarcasm": ["low"]},
                           "certainty", "medium", "some consistent evidence"))
    rules.append(FuzzyRule({"evidence": ["weak"], "neutrality": ["absent"]},
                           "certainty", "low", "little evidence"))
    rules.append(FuzzyRule({"mixedness": ["high"]},
                           "certainty", "low", "conflicting evidence", weight=0.8))
    rules.append(FuzzyRule({"sarcasm": ["medium"]},
                           "certainty", "low", "unclear whether sarcastic"))
    rules.append(FuzzyRule({"sarcasm": ["high"], "evidence": ["moderate", "strong"]},
                           "certainty", "medium", "clear sarcasm"))
    rules.append(FuzzyRule({"neutrality": ["present"], "polarity": WEAK},
                           "certainty", "high", "explicitly neutral statement", weight=0.9))
    return rules


def build_knowledge_base():
    """Put the variables and all rules together."""
    inputs, outputs = make_variables()
    rules = make_sentiment_rules() + make_certainty_rules()
    return FuzzyKnowledgeBase(inputs, outputs, rules)
