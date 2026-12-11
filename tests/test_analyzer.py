"""Tests for the whole analyzer, using real sentences."""

import pytest

from fuzzy_sentiment import SentimentAnalyzer, Settings


@pytest.fixture(scope="module")
def analyzer():
    return SentimentAnalyzer()


def sentiment_of(analyzer, text):
    return analyzer.analyze_sentiment(text)["sentiment"]


def score_of(analyzer, text):
    return analyzer.analyze_sentiment(text)["score"]


# --- The result has everything the README promises -------------------------

def test_result_has_all_fields(analyzer):
    result = analyzer.analyze_sentiment("This product is absolutely amazing!")
    for key in ["sentiment", "score", "confidence", "confidence_level", "explanation",
                "is_sarcastic", "sarcasm_confidence", "sarcasm_reasons", "tokens", "fuzzy"]:
        assert key in result
    assert result["sentiment"] == "very positive"
    assert 0 <= result["confidence"] <= 1
    assert result["confidence_level"] in ("high", "medium", "low", "very low")
    assert result["explanation"]


def test_tokens_explain_intensifiers(analyzer):
    result = analyzer.analyze_sentiment("This product is absolutely amazing!")
    reasons = {}
    for token in result["tokens"]:
        reasons[token["token"]] = token["reason"]
    assert "intensifier" in reasons["absolutely"]
    assert "positive" in reasons["amazing"]


def test_fuzzy_details_are_reported(analyzer):
    result = analyzer.analyze_sentiment("Great job!")
    assert set(result["fuzzy"]["inputs"]) == {"polarity", "sarcasm", "mixedness", "neutrality", "evidence"}
    assert result["fuzzy"]["fired_rules"]


def test_empty_text(analyzer):
    result = analyzer.analyze_sentiment("   ")
    assert result["sentiment"] == "neutral"
    assert result["confidence"] == 0
    assert result["explanation"] == "Empty text"


def test_non_string_input_is_rejected(analyzer):
    with pytest.raises(TypeError):
        analyzer.analyze_sentiment(None)


# --- Basic polarity ------------------------------------------------------------

@pytest.mark.parametrize("text", ["I love this!", "Great job!", "What a wonderful day", "I read a great book"])
def test_positive_texts(analyzer, text):
    assert "positive" in sentiment_of(analyzer, text)


@pytest.mark.parametrize("text", ["This is the worst experience ever.", "I hate it", "That was unfair."])
def test_negative_texts(analyzer, text):
    assert "negative" in sentiment_of(analyzer, text)


def test_text_without_sentiment_is_neutral(analyzer):
    assert sentiment_of(analyzer, "The meeting is at 3pm in room 4.") == "neutral"


# --- Negation -------------------------------------------------------------------

def test_negation_flips(analyzer):
    assert score_of(analyzer, "good") > 0
    assert score_of(analyzer, "not good") < 0
    assert score_of(analyzer, "not bad") > 0


def test_negation_reaches_a_few_words(analyzer):
    assert score_of(analyzer, "I don't think this is good.") < 0


def test_negation_stops_at_punctuation(analyzer):
    assert score_of(analyzer, "Not sure why, but it's great") > 0


def test_negation_does_not_flip_emoji(analyzer):
    assert "negative" in sentiment_of(analyzer, "I'm not very happy :(")
    assert "negative" in sentiment_of(analyzer, "not happy 😢")


def test_negated_intensifier_is_milder(analyzer):
    assert score_of(analyzer, "not good") < score_of(analyzer, "not very good") < 0


# --- Intensifiers ---------------------------------------------------------------

def test_intensifiers_make_stronger_or_weaker(analyzer):
    assert score_of(analyzer, "very good") > score_of(analyzer, "good") > score_of(analyzer, "slightly good")


def test_intensifier_needs_a_sentiment_word_after_it(analyzer):
    # "so" here is not an intensifier, and "pretty" here is an adjective
    assert sentiment_of(analyzer, "so I went home") == "neutral"
    assert score_of(analyzer, "a pretty dress") > 0
    assert score_of(analyzer, "pretty bad") < 0


# --- Emoji, emoticons, emphasis ---------------------------------------------------

@pytest.mark.parametrize("text, sign", [("😍", 1), ("👍", 1), ("😡", -1), ("💔", -1), (":)", 1), (":(", -1),
                                        ("<3", 1)])
def test_emoji_and_emoticons(analyzer, text, sign):
    assert score_of(analyzer, text) * sign > 0


def test_emoji_with_variation_selector(analyzer):
    assert score_of(analyzer, "❤️") > 0


def test_capitals_and_stretching_add_emphasis(analyzer):
    assert score_of(analyzer, "This is GOOD") > score_of(analyzer, "This is good")
    assert score_of(analyzer, "sooo goood") > score_of(analyzer, "good")


# --- Phrases, contrast and neutral phrases -------------------------------------

def test_phrases(analyzer):
    assert score_of(analyzer, "Could be better.") < 0
    assert score_of(analyzer, "I couldn't be happier!") > 0
    assert score_of(analyzer, "This is a waste of time.") < 0


def test_but_makes_the_second_part_count_more(analyzer):
    assert score_of(analyzer, "The camera is great but the battery is terrible.") < 0
    assert score_of(analyzer, "The battery is terrible but the camera is great.") > 0


@pytest.mark.parametrize("text", ["Neither good nor bad.", "meh", "It's okay, I guess.",
                                  "I have mixed feelings about it", "It was not good or bad, just average."])
def test_neutral_phrases(analyzer, text):
    result = analyzer.analyze_sentiment(text)
    assert result["sentiment"] == "neutral"
    assert result["is_explicitly_neutral"]


@pytest.mark.parametrize("text", ["I read a book", "That was unfair", "Look at that", "The north side"])
def test_neutral_words_are_not_found_inside_other_words(analyzer, text):
    # The old version matched "ok" inside "book", "fair" inside "unfair", "nor" inside "north"
    assert analyzer.analyze_sentiment(text)["neutral_cues"] == []


# --- Sarcasm ---------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Oh great, my flight got cancelled again.",
    "I just love being stuck in traffic for two hours 🙄",
    "Great, my phone died again.",
    "Thanks for breaking my car, really appreciate it.",
    'The "helpful" support team hung up on me.',
])
def test_sarcastic_praise_is_read_as_negative(analyzer, text):
    result = analyzer.analyze_sentiment(text)
    assert result["is_sarcastic"]
    assert "negative" in result["sentiment"]
    assert result["sarcasm_reasons"]


@pytest.mark.parametrize("text", ["Great job!", "I absolutely love this product!", "Great camera, love it.",
                                  "Absolutely brilliant work, everyone!!", "Thanks for your help!"])
def test_sincere_praise_is_not_sarcastic(analyzer, text):
    result = analyzer.analyze_sentiment(text)
    assert not result["is_sarcastic"]
    assert "positive" in result["sentiment"]


def test_thanks_for_nothing(analyzer):
    result = analyzer.analyze_sentiment("Thanks for nothing!!!")
    assert result["is_sarcastic"]
    assert "negative" in result["sentiment"]


def test_sarcasm_lowers_confidence(analyzer):
    sincere = analyzer.analyze_sentiment("Great job!")
    sarcastic = analyzer.analyze_sentiment("Well, that was helpful...")
    assert sarcastic["confidence"] < sincere["confidence"]


# --- Settings ---------------------------------------------------------------------

def test_extra_words_can_be_added():
    settings = Settings()
    settings.extra_words = {"slay": 2.5}
    custom = SentimentAnalyzer(settings)
    assert "positive" in custom.analyze_sentiment("You slay")["sentiment"]


def test_negation_scope_can_be_changed():
    settings = Settings()
    settings.negation_scope = 1
    custom = SentimentAnalyzer(settings)
    assert custom.analyze_sentiment("I don't think this is good.")["score"] > 0


def test_old_import_still_works():
    from SentimentAnalyzer import SentimentAnalyzer as OldName
    assert OldName().analyze_sentiment("Great job!")["sentiment"] == "very positive"
