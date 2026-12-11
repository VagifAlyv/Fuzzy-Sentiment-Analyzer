"""
Looks for clues that a text is sarcastic.

Each clue has a strength between 0 and 1. The clues are combined with the
"probabilistic OR" (a common way to combine fuzzy values):

    combined = 1 - (1 - clue1) * (1 - clue2) * ...

So two weak clues together give a stronger result, but the result never goes
above 1. The combined number becomes the fuzzy input "sarcasm"; the fuzzy rules
then decide what it means (for example: sarcastic praise is really criticism).

Note: spotting sarcasm from words alone is hard and will sometimes be wrong.
"""

import re

from . import word_lists

# Text in double quotes, e.g. the "helpful" support team
QUOTED_TEXT = re.compile(r"[\"“]\s*([^\"“”]{1,30}?)\s*[\"”]")


class SarcasmClue:
    def __init__(self, kind, strength, description):
        self.kind = kind                # short name, e.g. "phrase" or "emoji"
        self.strength = strength        # 0 to 1
        self.description = description  # explanation for the user

    def __str__(self):
        return "%s (%.2f)" % (self.description, self.strength)


def phrase_to_regex(phrase):
    """
    Build a regex that finds a whole phrase, ignoring commas, full stops and
    "!" between the words. "oh great" will match "oh , great" and "oh . great".
    """
    words = []
    for word in phrase.lower().split():
        words.append(re.escape(word))
    between_words = r"\s*(?:[,.!]+\s*)?"
    return re.compile(r"(?<![\w'])" + between_words.join(words) + r"(?![\w'])")


def combine_strengths(strengths):
    """Probabilistic OR: 1 - (1 - a) * (1 - b) * ..."""
    not_sarcastic = 1.0
    for strength in strengths:
        not_sarcastic *= 1.0 - strength
    return 1.0 - not_sarcastic


def strength_of(clue):
    return clue.strength


class SarcasmDetector:
    def __init__(self, settings):
        phrases = dict(word_lists.SARCASTIC_PHRASES)
        for phrase, strength in settings.extra_sarcastic_phrases.items():
            phrases[phrase.lower()] = strength

        self.phrase_patterns = []
        for phrase, strength in phrases.items():
            self.phrase_patterns.append((phrase_to_regex(phrase), strength, phrase))

        self.situation_patterns = []
        for pattern in word_lists.BAD_SITUATIONS:
            self.situation_patterns.append(re.compile(r"(?<![\w'])" + pattern + r"(?![\w'])"))

    def find_bad_situation(self, text):
        """Return the first bad situation found in the text ("stuck in traffic"), or None."""
        for pattern in self.situation_patterns:
            match = pattern.search(text)
            if match:
                return match.group(0)
        return None

    def detect(self, original_text, scores):
        """
        original_text  the text as the user wrote it
        scores         the TextScores from the word scorer

        Returns (sarcasm_score, list_of_clues).
        """
        clues = []
        tokens = scores.tokens
        word_scores = scores.word_scores

        # --- Clue 1: well-known sarcastic phrases ("yeah right") -------------------
        best_phrase = None
        best_strength = 0.0
        for pattern, strength, phrase in self.phrase_patterns:
            if pattern.search(scores.normal_text) and strength > best_strength:
                best_phrase = phrase
                best_strength = strength
        if best_phrase:
            clues.append(SarcasmClue("phrase", best_strength, "sarcastic phrase '%s'" % best_phrase))

        # --- Clues 2 to 6 are checked sentence by sentence --------------------------
        for sentence in scores.sentences:
            self.check_sentence(sentence, tokens, word_scores, clues)

        # --- Clue 7: eye-roll emoji and slow clapping ------------------------------
        best_emoji = None
        for token in tokens:
            if token.kind == "emoji" and token.normal in word_lists.SARCASTIC_EMOJI:
                if best_emoji is None or word_lists.SARCASTIC_EMOJI[token.normal] > word_lists.SARCASTIC_EMOJI[best_emoji]:
                    best_emoji = token.normal
        if best_emoji:
            clues.append(SarcasmClue("emoji", word_lists.SARCASTIC_EMOJI[best_emoji],
                                     "sarcastic emoji " + best_emoji))

        clap_count = 0
        has_words = False
        for token in tokens:
            if token.kind == "emoji" and token.normal == "👏":
                clap_count += 1
            if token.is_word():
                has_words = True
        if clap_count >= 2 and has_words:
            clues.append(SarcasmClue("emoji", 0.4, "clapping emoji between words"))

        # --- Clue 8: stretched words ("suuure", "riiight") -------------------------
        stretched_word = None
        is_affirmation = False
        for token in tokens:
            if token.stretched and token.normal in word_lists.STRETCHABLE_WORDS:
                if stretched_word is None:
                    stretched_word = token.text
                if token.normal in word_lists.AFFIRMATIONS:
                    is_affirmation = True
        if stretched_word:
            strength = 0.35
            if is_affirmation:
                strength = 0.5
            clues.append(SarcasmClue("stretched", strength, "drawn-out '%s'" % stretched_word))

        # --- Clue 9: "scare quotes" around a positive word -------------------------
        for match in QUOTED_TEXT.finditer(original_text):
            quoted_words = match.group(1).lower().split()
            if 0 < len(quoted_words) <= 3 and self.any_positive(quoted_words, word_scores):
                clues.append(SarcasmClue("quotes", 0.6, "scare quotes around '%s'" % match.group(1)))
                break

        # --- Clue 10: "?!" -----------------------------------------------------------
        for token in tokens:
            if token.is_punctuation() and ("?!" in token.normal or "!?" in token.normal):
                clues.append(SarcasmClue("punctuation", 0.15, "'?!' punctuation"))
                break

        # The same kind of clue in several sentences only counts once (the strongest).
        strongest = {}
        for clue in clues:
            if clue.kind not in strongest or clue.strength > strongest[clue.kind].strength:
                strongest[clue.kind] = clue
        unique_clues = list(strongest.values())
        unique_clues.sort(key=strength_of, reverse=True)

        strengths = []
        for clue in unique_clues:
            strengths.append(clue.strength)
        return combine_strengths(strengths), unique_clues

    def check_sentence(self, sentence, tokens, word_scores, clues):
        """Clues that need to look at one sentence at a time."""
        word_indexes = []
        for index in sentence:
            if tokens[index].is_word():
                word_indexes.append(index)
        if not word_indexes:
            return

        sentence_text = " ".join(tokens[index].normal for index in sentence)

        positive = 0.0
        negative = 0.0
        for index in sentence:
            if word_scores[index].score > 0:
                positive += word_scores[index].score
            elif word_scores[index].score < 0:
                negative += -word_scores[index].score

        situation = self.find_bad_situation(sentence_text)

        # --- Clue 2: "Great, the train is late again." --------------------------------
        # A positive word, then a comma, then bad news.
        first = word_indexes[0]
        if tokens[first].normal in word_lists.FILLER_OPENERS and len(word_indexes) > 1:
            first = word_indexes[1]      # skip "Oh" in "Oh great, ..."
        after = first + 1
        if (tokens[first].normal in word_lists.SARCASTIC_OPENERS
                and after < len(tokens)
                and tokens[after].is_punctuation()
                and tokens[after].normal in (",", "!", "...", ".")):
            negative_after = 0.0
            rest_words = []
            for index in sentence:
                if index > after:
                    rest_words.append(tokens[index].normal)
                    if word_scores[index].score < 0:
                        negative_after += -word_scores[index].score
            situation_after = self.find_bad_situation(" ".join(rest_words))

            if negative_after > 0.5 or situation_after:
                if situation_after:
                    what = "'%s'" % situation_after
                else:
                    what = "negative content"
                clues.append(SarcasmClue("opener", 0.65, "'%s' followed by %s" % (tokens[first].text, what)))

        # --- Clue 3: "I love being stuck in traffic." -----------------------------------
        # Positive feelings about a bad situation.
        if situation:
            feeling_word = None
            for index in word_indexes:
                if tokens[index].normal in word_lists.FEELING_WORDS and word_scores[index].score > 0:
                    feeling_word = tokens[index].text
                    break
            if feeling_word:
                clues.append(SarcasmClue("contrast", 0.6, "positive '%s' about bad situation '%s'"
                                         % (feeling_word, situation)))
            elif positive > 0:
                clues.append(SarcasmClue("contrast", 0.4, "positive words about bad situation '%s'" % situation))

        # --- Clue 4: "Thanks" in a negative sentence -------------------------------------
        says_thanks = False
        for index in word_indexes:
            if tokens[index].normal in ("thanks", "thank", "thx"):
                says_thanks = True
        already_has_phrase = False
        for clue in clues:
            if clue.kind == "phrase":
                already_has_phrase = True
        if says_thanks and (negative > 1.0 or situation) and not already_has_phrase:
            clues.append(SarcasmClue("thanks", 0.35, "thanks combined with negative content"))

        # --- Clue 5: "Well, that was helpful..." ----------------------------------------
        # A positive sentence that trails off.
        last = sentence[-1]
        if tokens[last].normal == "..." and positive > negative and positive > 0:
            clues.append(SarcasmClue("ellipsis", 0.4, "positive statement trailing off with '...'"))

        # --- Clue 6: "Oh, wonderful." / "Well, that's great." ----------------------------
        first_word = word_indexes[0]
        if (tokens[first_word].normal in word_lists.FILLER_OPENERS
                and first_word + 1 < len(tokens)
                and tokens[first_word + 1].normal == ","
                and positive > negative):
            clues.append(SarcasmClue("filler", 0.25, "'%s,' before praise" % tokens[first_word].text))

    def any_positive(self, words, word_scores):
        """True if any of these words has a positive score in the text."""
        for word in words:
            for ws in word_scores:
                if ws.token.normal == word:
                    if ws.base_score > 0:
                        return True
                    break
        return False
