"""
Gives every token a sentiment score, then sums the scores up into the
numbers the fuzzy system needs: polarity, mixedness, neutrality and evidence.

Things it takes care of:
    negation       "not good"            -> the score of "good" is flipped
    intensifiers   "very good"           -> the score of "good" is multiplied
    phrases        "could be better"     -> one score for the whole phrase
    contrast       "bad, but great"      -> the part after "but" counts more
    emphasis       "GOOD", "goood", "!"  -> the score gets a little stronger
    neutral talk   "neither good nor bad" -> those words don't count
"""

import math
import re

from . import word_lists
from .tokenizer import Tokenizer, split_into_sentences, tokens_to_text


class WordScore:
    """The score of one token, plus the reasons for it."""

    def __init__(self, token):
        self.token = token
        self.base_score = 0.0       # score from the word list, before any changes
        self.unweighted = 0.0       # score after changes, but before the "but" weighting
        self.score = 0.0            # final score (-4 to 4 scale)
        self.role = "other"         # sentiment / negation / intensifier / contrast / phrase / punctuation / other
        self.reasons = []           # human-readable notes
        self.phrase = None          # the full phrase text, if this token starts a phrase

    def display_text(self):
        if self.phrase:
            return self.phrase
        return self.token.text

    def impact(self):
        """The score squeezed into the range -1 to 1."""
        value = self.score / 4.0
        return max(-1.0, min(1.0, value))

    def reason_text(self):
        if not self.reasons:
            return "no sentiment value"
        return "; ".join(self.reasons)


class TextScores:
    """Everything the word scorer found out about a text."""

    def __init__(self):
        self.tokens = []
        self.word_scores = []
        self.sentences = []
        self.normal_text = ""
        self.polarity = 0.0
        self.mixedness = 0.0
        self.evidence = 0.0
        self.neutrality = 0.0
        self.neutral_phrases_found = []

    def sentiment_words(self):
        """Tokens that actually carry a (non-zero) score."""
        found = []
        for word_score in self.word_scores:
            if word_score.role in ("sentiment", "phrase") and word_score.score != 0:
                found.append(word_score)
        return found


def sort_by_word_count(phrase_dict):
    """Turn {"a b": 1, "a b c": 2} into [(["a","b","c"], 2), (["a","b"], 1)] (longest first)."""
    pairs = []
    for phrase, value in phrase_dict.items():
        pairs.append((phrase.split(), value))
    pairs.sort(key=word_count, reverse=True)
    return pairs


def word_count(pair):
    return len(pair[0])


class WordScorer:
    def __init__(self, settings):
        self.settings = settings

        # The word list: VADER plus our own words plus any words from the settings.
        self.lexicon = word_lists.load_lexicon()
        for word, score in settings.extra_words.items():
            self.lexicon[word.lower()] = score

        self.emoji_descriptions = word_lists.load_emoji_descriptions()

        # Emoticons are the lexicon entries that contain : ; or =  (plus hearts)
        emoticons = set()
        for entry in self.lexicon:
            if ":" in entry or ";" in entry or "=" in entry or entry in ("<3", "</3"):
                emoticons.add(entry)

        # Every word we know about (used to repair stretched words like "goood").
        known_words = set(self.lexicon)
        known_words.update(word_lists.NEGATIONS)
        known_words.update(settings.intensifiers)
        known_words.update(word_lists.CONTRAST_WORDS)
        known_words.update(word_lists.CONTEXT_WORDS)
        known_words.update(word_lists.STRETCHABLE_WORDS)

        known_emoji = set(self.emoji_descriptions)
        known_emoji.update(word_lists.EMOJI_SCORES)

        self.tokenizer = Tokenizer(emoticons, known_emoji, known_words)
        self.phrases = sort_by_word_count(word_lists.PHRASES)
        self.intensifier_phrases = sort_by_word_count(word_lists.INTENSIFIER_PHRASES)

    # -----------------------------------------------------------------------
    # Looking up scores
    # -----------------------------------------------------------------------

    def emoji_score(self, emoji):
        if emoji in word_lists.EMOJI_SCORES:
            return word_lists.EMOJI_SCORES[emoji]
        # Otherwise score the words of its description, e.g. "smiling face" -> "smiling"
        description = self.emoji_descriptions.get(emoji, "")
        total = 0.0
        for word in description.split():
            total += self.lexicon.get(word, 0.0)
        return max(-3.0, min(3.0, total))

    def look_up_score(self, tokens, index):
        """
        The word-list score of tokens[index], ignoring negation etc.
        Returns (score, kind) where kind is "emoji", "emoticon" or "word".
        """
        token = tokens[index]

        if token.kind == "emoji":
            return self.emoji_score(token.normal), "emoji"

        if token.kind == "emoticon":
            score = self.lexicon.get(token.normal)
            if score is None:
                score = self.lexicon.get(token.normal.lower(), 0.0)
            return score, "emoticon"

        if token.kind != "word":
            return 0.0, ""

        word = token.normal
        if word in word_lists.CONTEXT_WORDS:
            return self.context_word_score(tokens, index), "word"
        return self.lexicon.get(word, 0.0), "word"

    def context_word_score(self, tokens, index):
        """Scores for words like "like", "well" and "kind" that depend on their neighbours."""
        word = tokens[index].normal

        previous_word = None
        if index > 0 and tokens[index - 1].is_word():
            previous_word = tokens[index - 1].normal
        next_token = None
        if index + 1 < len(tokens):
            next_token = tokens[index + 1]

        # "it looks like rain" -> no feeling.  "I like it" -> positive.
        if word == "like" and previous_word not in word_lists.WORDS_BEFORE_LIKE:
            return 0.0
        # "Well, ..." at the start of a sentence is just a filler word.
        if word == "well":
            if previous_word is None:
                return 0.0
            if next_token is not None and next_token.normal == ",":
                return 0.0
        # "kind of" is a softener, not the word "kind".
        if word == "kind" and next_token is not None and next_token.normal == "of":
            return 0.0

        return word_lists.CONTEXT_WORDS[word]

    def find_phrase(self, tokens, index, phrase_list):
        """If one of the phrases starts at tokens[index], return (words, value). Else None."""
        for words, value in phrase_list:
            end = index + len(words)
            if end > len(tokens):
                continue
            matches = True
            for offset in range(len(words)):
                token = tokens[index + offset]
                if not token.is_word() or token.normal != words[offset]:
                    matches = False
                    break
            if matches:
                return words, value
        return None

    def sentiment_word_ahead(self, tokens, index):
        """
        Is there a sentiment word (or another intensifier) a few words after
        tokens[index]? Used so that "so" in "so I left" is not an intensifier,
        but "so" in "so good" is.
        """
        words_seen = 0
        for next_index in range(index + 1, len(tokens)):
            token = tokens[next_index]
            if token.is_punctuation():
                return False
            if token.kind in ("emoji", "emoticon"):
                return True
            if not token.is_word():
                continue

            words_seen += 1
            if words_seen > self.settings.intensifier_reach:
                return False

            score, kind = self.look_up_score(tokens, next_index)
            if score != 0:
                return True
            if token.normal in self.settings.intensifiers:
                return True
            if self.find_phrase(tokens, next_index, self.phrases):
                return True
        return False

    # -----------------------------------------------------------------------
    # "but" / "although" weighting
    # -----------------------------------------------------------------------

    def clause_weights(self, tokens, sentences):
        """A weight per token: 0.5 before "but", 1.5 after it (default settings)."""
        before = self.settings.weight_before_but
        after = self.settings.weight_after_but
        weights = [1.0] * len(tokens)

        for sentence in sentences:
            # "X but Y"
            for position, index in enumerate(sentence):
                token = tokens[index]
                if position > 0 and token.is_word() and token.normal in word_lists.CONTRAST_WORDS:
                    for earlier in sentence[:position]:
                        weights[earlier] *= before
                    for later in sentence[position + 1:]:
                        weights[later] *= after
                    break

            # "Although X, Y" (only when the sentence starts with "although")
            first_word = None
            for index in sentence:
                if tokens[index].is_word():
                    first_word = tokens[index].normal
                    break
            if first_word in word_lists.CONCESSIVE_WORDS:
                comma = None
                for index in sentence:
                    if tokens[index].normal in (",", ";"):
                        comma = index
                        break
                if comma is not None:
                    for index in sentence:
                        if index < comma:
                            weights[index] *= before
                        else:
                            weights[index] *= after
        return weights

    def exclamations_per_token(self, tokens, sentences):
        """For each token: how many "!" its sentence has (at most 3)."""
        counts = [0] * len(tokens)
        for sentence in sentences:
            total = 0
            for index in sentence:
                if tokens[index].is_punctuation():
                    total += tokens[index].normal.count("!")
            for index in sentence:
                counts[index] = min(total, 3)
        return counts

    # -----------------------------------------------------------------------
    # The main method
    # -----------------------------------------------------------------------

    def score_text(self, text):
        settings = self.settings
        result = TextScores()

        tokens = self.tokenizer.tokenize(text)
        sentences = split_into_sentences(tokens)
        weights = self.clause_weights(tokens, sentences)
        exclamations = self.exclamations_per_token(tokens, sentences)

        word_scores = []
        for token in tokens:
            word_scores.append(WordScore(token))

        # State while walking through the text from left to right:
        negation_words_left = 0    # how many more words the current "not" can flip
        negation_word = ""         # which word started the negation
        waiting_intensifiers = []  # e.g. [("very", 1.3)], waiting for a sentiment word
        intensifier_words_left = 0
        skip_until = -1            # used to skip the rest of a multi-word phrase

        for index, token in enumerate(tokens):
            ws = word_scores[index]

            if index < skip_until:
                continue

            # --- Punctuation ends negations and intensifiers -------------------
            if token.is_punctuation():
                ws.role = "punctuation"
                negation_words_left = 0
                waiting_intensifiers = []
                intensifier_words_left = 0
                continue

            score = 0.0
            source = ""

            phrase = None
            intensifier_phrase = None
            if token.is_word():
                phrase = self.find_phrase(tokens, index, self.phrases)
                intensifier_phrase = self.find_phrase(tokens, index, self.intensifier_phrases)

            # --- 1. A phrase with its own score ("could be better") --------------
            if phrase:
                words, score = phrase
                phrase_name = " ".join(words)
                skip_until = index + len(words)
                for other in range(index + 1, skip_until):
                    word_scores[other].role = "phrase"
                    word_scores[other].reasons.append("part of phrase '%s'" % phrase_name)

                ws.role = "phrase"
                surface_words = []
                for t in tokens[index:skip_until]:
                    surface_words.append(t.text)
                ws.phrase = " ".join(surface_words)
                source = "phrase '%s'" % phrase_name

                if score == 0.0:
                    # e.g. "not only": stops "not" from flipping anything
                    ws.reasons.append(source + " (cancels negation)")
                    negation_words_left = 0
                    waiting_intensifiers = []
                    continue

            # --- 2. A multi-word intensifier ("kind of", "a bit") -----------------
            elif intensifier_phrase and self.sentiment_word_ahead(tokens, index + len(intensifier_phrase[0]) - 1):
                words, multiplier = intensifier_phrase
                skip_until = index + len(words)
                for other in range(index, skip_until):
                    word_scores[other].role = "intensifier"
                ws.reasons.append("%s '%s' (%gx)" % (intensifier_kind(multiplier), " ".join(words), multiplier))
                waiting_intensifiers.append((" ".join(words), multiplier))
                intensifier_words_left = settings.intensifier_reach
                continue

            # --- 3. A negation ("not", "never", "don't") ---------------------------
            elif token.is_word() and word_lists.is_negation(token.normal):
                # Every negation starts a new scope, so "neither good nor bad" flips both words.
                ws.role = "negation"
                negation_words_left = settings.negation_scope
                negation_word = token.normal
                ws.reasons.append("negation (flips the next %d words)" % settings.negation_scope)
                continue

            # --- 4. A one-word intensifier ("very", "slightly") --------------------
            elif (token.is_word() and token.normal in settings.intensifiers
                  and self.sentiment_word_ahead(tokens, index)):
                multiplier = settings.intensifiers[token.normal]
                ws.role = "intensifier"
                ws.reasons.append("%s (%gx)" % (intensifier_kind(multiplier), multiplier))
                waiting_intensifiers.append((token.normal, multiplier))
                intensifier_words_left = settings.intensifier_reach
                continue

            # --- 5. A contrast word ("but", "however") ----------------------------
            elif token.is_word() and token.normal in word_lists.CONTRAST_WORDS:
                ws.role = "contrast"
                ws.reasons.append("contrast: before x%g, after x%g"
                                  % (settings.weight_before_but, settings.weight_after_but))
                negation_words_left = 0
                waiting_intensifiers = []
                continue

            # --- 6. Any other token: look up its score -----------------------------
            else:
                score, source = self.look_up_score(tokens, index)

            # A word without sentiment just uses up negation/intensifier reach.
            if score == 0.0:
                if token.is_word():
                    negation_words_left = max(0, negation_words_left - 1)
                    intensifier_words_left -= 1
                    if intensifier_words_left <= 0:
                        waiting_intensifiers = []
                continue

            # --- A sentiment word: apply all the changes ---------------------------
            ws.base_score = score
            if ws.role != "phrase":
                ws.role = "sentiment"
            if source in ("word", "emoji", "emoticon"):
                if score > 0:
                    ws.reasons.append("positive %s (%+.2f)" % (source, score / 4))
                else:
                    ws.reasons.append("negative %s (%+.2f)" % (source, score / 4))
            else:
                ws.reasons.append("%s (%+.2f)" % (source, score / 4))

            # Negation only flips words. An emoji or emoticon is the writer's own
            # reaction, so "not happy :(" must keep the ":(" negative.
            is_negated = negation_words_left > 0 and token.is_word()

            # Intensifiers
            if waiting_intensifiers:
                multiplier = 1.0
                names = []
                for name, value in waiting_intensifiers:
                    multiplier *= value
                    names.append("'%s'" % name)
                names = ", ".join(names)

                if is_negated and multiplier > 1:
                    # "not very good" is milder than "not good", so the intensifier now softens.
                    multiplier = 1 / multiplier
                    ws.reasons.append("intensifier %s softened by the negation (%.2fx)" % (names, multiplier))
                else:
                    ws.reasons.append("changed by %s (%.2fx)" % (names, multiplier))
                score *= multiplier

            # Negation
            if is_negated:
                score = -score * settings.negation_factor
                ws.reasons.append("flipped by '%s'" % negation_word)

            # Emphasis
            if token.all_caps:
                score *= settings.caps_boost
                ws.reasons.append("ALL CAPS emphasis")
            if token.stretched:
                score *= settings.stretched_boost
                ws.reasons.append("stretched spelling")
            if exclamations[index]:
                score *= 1 + settings.exclamation_boost * exclamations[index]
                ws.reasons.append("exclamation emphasis (%d x '!')" % exclamations[index])

            # "but" / "although" weighting
            ws.unweighted = score
            if weights[index] != 1.0:
                score *= weights[index]
                ws.reasons.append("clause weight x%g" % weights[index])

            ws.score = score

            # This sentiment word used up the waiting intensifiers.
            waiting_intensifiers = []
            intensifier_words_left = 0
            if token.is_word():
                negation_words_left = max(0, negation_words_left - 1)

        result.tokens = tokens
        result.word_scores = word_scores
        result.sentences = sentences
        result.normal_text = tokens_to_text(tokens)

        self.handle_neutral_phrases(result)
        self.compute_fuzzy_inputs(result)
        return result

    # -----------------------------------------------------------------------
    # Neutral phrases and the final numbers
    # -----------------------------------------------------------------------

    def handle_neutral_phrases(self, result):
        """
        Find neutral phrases ("meh", "it's okay") and set the scores of the
        words inside them to 0: "okay" in "it's okay" is not real praise.
        """
        # Where does each token start inside result.normal_text?
        start_positions = []
        position = 0
        for token in result.tokens:
            start_positions.append(position)
            position += len(token.normal) + 1   # +1 for the space between tokens

        for pattern, strength, name in word_lists.NEUTRAL_PHRASES:
            matches = list(re.finditer(pattern, result.normal_text))
            if not matches:
                continue

            result.neutral_phrases_found.append(name)
            # Combine strengths with "probabilistic OR": 1 - (1 - a) * (1 - b)
            result.neutrality = 1 - (1 - result.neutrality) * (1 - strength)

            for match in matches:
                for index, ws in enumerate(result.word_scores):
                    inside = match.start() <= start_positions[index] < match.end()
                    if inside and ws.score != 0:
                        ws.score = 0.0
                        ws.unweighted = 0.0
                        ws.reasons.append("inside neutral phrase '%s' (not counted)" % name)

    def compute_fuzzy_inputs(self, result):
        settings = self.settings

        positive_total = 0.0
        negative_total = 0.0
        positive_unweighted = 0.0
        negative_unweighted = 0.0
        for ws in result.word_scores:
            if ws.score > 0:
                positive_total += ws.score
            elif ws.score < 0:
                negative_total += -ws.score
            if ws.unweighted > 0:
                positive_unweighted += ws.unweighted
            elif ws.unweighted < 0:
                negative_unweighted += -ws.unweighted

        # Polarity: the overall direction, squeezed into -1..1
        total = positive_total - negative_total
        if total == 0:
            result.polarity = 0.0
        else:
            result.polarity = total / math.sqrt(total * total + settings.polarity_softness)

        # Mixedness: 1 when positive and negative are equally strong, 0 when only one kind exists.
        # We use the scores before the "but" weighting: "terrible, but amazing" is mixed.
        if positive_unweighted > 0 and negative_unweighted > 0:
            smaller = min(positive_unweighted, negative_unweighted)
            larger = max(positive_unweighted, negative_unweighted)
            result.mixedness = smaller / larger
        else:
            result.mixedness = 0.0

        # Evidence: how much sentiment there is at all, squeezed into 0..1
        result.evidence = 1.0 - math.exp(-(positive_total + negative_total) / settings.evidence_scale)


def intensifier_kind(multiplier):
    if multiplier < 1:
        return "softener"
    return "intensifier"
