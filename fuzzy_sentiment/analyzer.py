"""
The SentimentAnalyzer: the class you actually use.

What happens to a text:

    text
     │
     ├─ WordScorer ......... scores every word  -> polarity, mixedness, neutrality, evidence
     ├─ SarcasmDetector .... looks for clues    -> sarcasm
     │
     └─ fuzzy system ....... rules.py           -> sentiment score + certainty (= confidence)
"""

from .fuzzy_logic import run_fuzzy_system
from .rules import build_knowledge_base
from .sarcasm import SarcasmDetector
from .settings import Settings
from .word_scorer import WordScorer


class SentimentAnalyzer:
    """
    Example:
        analyzer = SentimentAnalyzer()
        result = analyzer.analyze_sentiment("This product is absolutely amazing!")
        print(result["sentiment"])     # very positive
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = Settings()
        self.settings = settings
        self.knowledge_base = build_knowledge_base()
        self.word_scorer = WordScorer(settings)
        self.sarcasm_detector = SarcasmDetector(settings)

    def analyze_sentiment(self, text):
        """Analyse one text and return a dictionary with the result."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        # Step 1: score the words
        scores = self.word_scorer.score_text(text)

        # Step 2: look for sarcasm
        sarcasm_score, sarcasm_clues = self.sarcasm_detector.detect(text, scores)

        # Step 3: run the fuzzy system
        fuzzy_inputs = {
            "polarity": scores.polarity,
            "sarcasm": sarcasm_score,
            "mixedness": scores.mixedness,
            "neutrality": scores.neutrality,
            "evidence": scores.evidence,
        }
        fuzzy = run_fuzzy_system(self.knowledge_base, fuzzy_inputs)

        # Step 4: read the answers
        sentiment_score = fuzzy["outputs"]["sentiment"]
        if sentiment_score is None:      # no rule fired at all
            sentiment_score = 0.0
        if abs(sentiment_score) < 0.0005:
            sentiment_score = 0.0        # avoid printing "-0.00"

        confidence = fuzzy["outputs"]["certainty"]
        if confidence is None or len(scores.tokens) == 0:
            confidence = 0.0
        confidence = round(confidence, 3)   # round first, so the level matches the number shown

        sentiment_variable = self.knowledge_base.outputs["sentiment"]
        sentiment_term = sentiment_variable.best_term(sentiment_score)    # e.g. "very_positive"
        sentiment_label = sentiment_term.replace("_", " ")               # e.g. "very positive"

        is_sarcastic = sarcasm_score >= self.settings.sarcasm_threshold
        is_neutral_phrase = fuzzy["memberships"]["neutrality"]["present"] > 0.5

        if len(scores.tokens) == 0:
            explanation = "Empty text"
        else:
            explanation = self.explain(scores, sarcasm_score, sarcasm_clues, is_sarcastic, fuzzy)

        sarcasm_reasons = []
        for clue in sarcasm_clues:
            sarcasm_reasons.append(str(clue))

        return {
            "text": text,
            "sentiment": sentiment_label,
            "score": round(sentiment_score, 3),
            "confidence": round(confidence, 3),
            "confidence_level": self.confidence_level(confidence),
            "explanation": explanation,
            "is_sarcastic": is_sarcastic,
            "sarcasm_confidence": round(sarcasm_score, 3),
            "sarcasm_reasons": sarcasm_reasons,
            "is_explicitly_neutral": is_neutral_phrase,
            "neutral_cues": list(scores.neutral_phrases_found),
            "tokens": self.token_details(scores),
            "fuzzy": self.fuzzy_details(fuzzy_inputs, fuzzy),
        }

    def analyze(self, text):
        """A shorter name for analyze_sentiment."""
        return self.analyze_sentiment(text)

    def analyze_batch(self, texts):
        """Analyse a list of texts."""
        results = []
        for text in texts:
            results.append(self.analyze_sentiment(text))
        return results

    # -----------------------------------------------------------------------
    # Helpers for building the result
    # -----------------------------------------------------------------------

    def confidence_level(self, confidence):
        if confidence >= self.settings.confidence_high:
            return "high"
        if confidence >= self.settings.confidence_medium:
            return "medium"
        if confidence >= self.settings.confidence_low:
            return "low"
        return "very low"

    def token_details(self, scores):
        details = []
        for ws in scores.word_scores:
            # Leave out plain punctuation, it has nothing to say.
            if ws.token.is_punctuation() and not ws.reasons:
                continue
            details.append({
                "token": ws.token.text,
                "impact": round(ws.impact(), 3),
                "reason": ws.reason_text(),
            })
        return details

    def fuzzy_details(self, fuzzy_inputs, fuzzy):
        """The inner workings of the fuzzy system, for anyone who wants to look."""
        inputs = {}
        for name, value in fuzzy_inputs.items():
            variable = self.knowledge_base.inputs[name]
            inputs[name] = round(variable.clamp(value), 3)

        memberships = {}
        for variable_name, terms in fuzzy["memberships"].items():
            memberships[variable_name] = {}
            for term, degree in terms.items():
                if degree > 0:
                    memberships[variable_name][term] = round(degree, 3)

        fired_rules = []
        for rule, strength in fuzzy["active_rules"]:
            fired_rules.append({"rule": str(rule), "strength": round(strength, 3)})

        output_sets = {}
        for output_name, terms in fuzzy["combined"].items():
            output_sets[output_name] = {}
            for term, strength in terms.items():
                if strength > 0:
                    output_sets[output_name][term] = round(strength, 3)

        return {
            "inputs": inputs,
            "memberships": memberships,
            "fired_rules": fired_rules,
            "output_sets": output_sets,
        }

    def explain(self, scores, sarcasm_score, sarcasm_clues, is_sarcastic, fuzzy):
        """Build a short, human-readable explanation."""
        sentences = []

        # Which words mattered most?
        strongest_words = scores.sentiment_words()
        strongest_words.sort(key=absolute_score, reverse=True)
        strongest_words = strongest_words[:3]

        if strongest_words:
            if scores.polarity > 0.05:
                direction = "positive"
            elif scores.polarity < -0.05:
                direction = "negative"
            else:
                direction = "balanced"
            word_list = []
            for ws in strongest_words:
                word_list.append("'%s' (%+.2f)" % (ws.display_text(), ws.impact()))
            sentences.append("Wording is %s (polarity %+.2f), driven by %s."
                             % (direction, scores.polarity, ", ".join(word_list)))
        else:
            sentences.append("No sentiment-bearing words found.")

        if scores.mixedness >= 0.4:
            sentences.append("Positive and negative wording are mixed (mixedness %.2f)." % scores.mixedness)

        if scores.neutral_phrases_found:
            quoted = []
            for name in scores.neutral_phrases_found:
                quoted.append("'%s'" % name)
            sentences.append("Neutral phrasing: %s." % ", ".join(quoted))

        if sarcasm_clues:
            if is_sarcastic:
                start = "Sarcasm detected"
            else:
                start = "Possible sarcasm"
            descriptions = []
            for clue in sarcasm_clues:
                descriptions.append(clue.description)
            sentences.append("%s (%.2f): %s." % (start, sarcasm_score, "; ".join(descriptions)))

        # The strongest rule that decided the sentiment.
        for rule, strength in fuzzy["active_rules"]:
            if rule.output == "sentiment":
                sentences.append("Strongest rule (%.2f): %s -> %s."
                                 % (strength, rule.description, rule.output_term.replace("_", " ")))
                break

        return " ".join(sentences)


def absolute_score(word_score):
    """Helper for sorting words by how strong they are."""
    return abs(word_score.score)
