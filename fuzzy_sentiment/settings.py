"""
All the numbers you can tweak, in one place.

Usage:
    from fuzzy_sentiment import SentimentAnalyzer, Settings

    settings = Settings()
    settings.negation_scope = 5
    analyzer = SentimentAnalyzer(settings)
"""

from . import word_lists


class Settings:
    def __init__(self):
        # --- Confidence levels -------------------------------------------------
        # The confidence number (0 to 1) is turned into a word using these limits.
        self.confidence_high = 0.7
        self.confidence_medium = 0.5
        self.confidence_low = 0.3

        # --- Sarcasm -----------------------------------------------------------
        # The text is flagged as sarcastic when the sarcasm score reaches this.
        self.sarcasm_threshold = 0.5

        # --- Negation ----------------------------------------------------------
        # How many words after "not" can be flipped: "I don't think this is good".
        self.negation_scope = 4
        # A flipped word is also weakened: "not good" is less strong than "bad".
        self.negation_factor = 0.74

        # --- Intensifiers ------------------------------------------------------
        # word -> multiplier (see word_lists.py). Copy, so changes stay local.
        self.intensifiers = dict(word_lists.INTENSIFIERS)
        # How many words ahead an intensifier can reach: "very much good".
        self.intensifier_reach = 2

        # --- "but" and "although" ---------------------------------------------
        # "The food was bad, but the service was great": the part after "but" counts more.
        self.weight_before_but = 0.5
        self.weight_after_but = 1.5

        # --- Emphasis ----------------------------------------------------------
        self.caps_boost = 1.25          # "This is GOOD"
        self.stretched_boost = 1.15     # "goooood"
        self.exclamation_boost = 0.1    # +10% per "!" in the sentence (up to 3)

        # --- Turning word scores into fuzzy inputs -----------------------------
        # polarity = total / sqrt(total² + polarity_softness)  -> always between -1 and 1
        self.polarity_softness = 8.0
        # evidence = 1 - e^(-amount_of_sentiment / evidence_scale) -> between 0 and 1
        self.evidence_scale = 3.0

        # --- Your own words ----------------------------------------------------
        # Extra words and scores (-4 to 4), e.g. {"slay": 2.5}
        self.extra_words = {}
        # Extra sarcastic phrases and strengths (0 to 1), e.g. {"love that for you": 0.5}
        self.extra_sarcastic_phrases = {}
