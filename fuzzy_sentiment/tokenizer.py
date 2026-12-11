"""
Splits text into tokens (words, emoji, emoticons and punctuation).

Unlike a simple `text.split()`, this keeps the things that matter for sentiment:
    - emoji like 😍 and emoticons like :) or <3
    - contractions like "don't" stay one word
    - stretched words like "sooo" are recognised (and turned into "so")
    - WORDS IN CAPITALS are marked, because they add emphasis
    - punctuation like "!", "?" and "..." is kept
"""

import re

# A word is letters/digits, optionally joined by - or ' (e.g. "don't", "so-so").
WORD_PATTERN = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")

# Punctuation we care about: "...", "…", "!!!", "?!", ".", ",", ";", ":"
PUNCTUATION_PATTERN = re.compile(r"\.{2,}|…|[!?]+|[.,;:]")

# Three or more of the same letter in a row, like the "ooo" in "sooo".
STRETCHED_PATTERN = re.compile(r"(.)\1{2,}")

# Invisible characters that can follow an emoji (colour/skin tone variations).
EMOJI_EXTRAS = ["︎", "️", "⃣", "‍"]
for code in range(0x1F3FB, 0x1F400):  # skin tones
    EMOJI_EXTRAS.append(chr(code))


class Token:
    """One piece of the text."""

    def __init__(self, text, normal, kind, stretched=False, all_caps=False):
        self.text = text              # exactly as written, e.g. "Sooo"
        self.normal = normal          # cleaned-up form used for lookups, e.g. "so"
        self.kind = kind              # "word", "emoji", "emoticon", "punct" or "symbol"
        self.stretched = stretched    # True for "sooo", "riiight", ...
        self.all_caps = all_caps      # True for "GOOD" in "This is GOOD"

    def is_word(self):
        return self.kind == "word"

    def is_punctuation(self):
        return self.kind == "punct"

    def ends_sentence(self):
        if self.kind != "punct":
            return False
        for mark in [".", "!", "?"]:
            if mark in self.normal:
                return True
        return False

    def __repr__(self):
        return "Token(%r)" % self.text


def remove_emoji_extras(text):
    """Remove the invisible emoji variation characters, so ❤️ becomes ❤."""
    result = ""
    for character in text:
        if character not in EMOJI_EXTRAS:
            result += character
    return result


class Tokenizer:
    def __init__(self, emoticons, known_emoji, known_words):
        """
        emoticons    collection of emoticons to recognise, like ":)" and "<3"
        known_emoji  collection of emoji characters we have scores for
        known_words  collection of words we know (used to fix stretched words)
        """
        self.emoticons = set(emoticons)
        self.longest_emoticon = 0
        for emoticon in self.emoticons:
            self.longest_emoticon = max(self.longest_emoticon, len(emoticon))

        self.known_emoji = set()
        for emoji in known_emoji:
            self.known_emoji.add(remove_emoji_extras(emoji))

        self.known_words = known_words

    def unstretch(self, word):
        """
        Turn "goooood" into "good" and "sooo" into "so".
        Returns (cleaned_word, was_stretched).
        """
        word = word.lower().replace("’", "'")
        if not STRETCHED_PATTERN.search(word):
            return word, False

        # First try keeping two letters ("goooood" -> "good"), then one ("sooo" -> "so").
        with_two_letters = STRETCHED_PATTERN.sub(r"\1\1", word)
        if with_two_letters in self.known_words:
            return with_two_letters, True
        with_one_letter = STRETCHED_PATTERN.sub(r"\1", word)
        return with_one_letter, True

    def find_emoticon(self, text, position):
        """If an emoticon starts at `position`, return it. Otherwise return None."""
        # Emoticons must stand on their own: "great :)" yes, "http://" no.
        if position > 0 and not text[position - 1].isspace():
            return None

        # Try the longest possible emoticon first, so ":-))" wins over ":-)".
        for length in range(self.longest_emoticon, 1, -1):
            piece = text[position:position + length]
            if len(piece) < length or piece not in self.emoticons:
                continue
            end = position + length
            if end == len(text) or text[end].isspace() or text[end] in ".,!?;":
                return piece
        return None

    def tokenize(self, text):
        tokens = []

        # If the whole text is in capitals, capitals are not special emphasis.
        text_has_lowercase = False
        for character in text:
            if character.islower():
                text_has_lowercase = True
                break

        position = 0
        while position < len(text):
            character = text[position]

            # 1. Skip spaces.
            if character.isspace():
                position += 1
                continue

            # 2. Emoticons like :) or <3
            emoticon = self.find_emoticon(text, position)
            if emoticon is not None:
                tokens.append(Token(emoticon, emoticon, "emoticon"))
                position += len(emoticon)
                continue

            # 3. Words
            match = WORD_PATTERN.match(text, position)
            if match:
                word = match.group(0)
                normal, stretched = self.unstretch(word)
                all_caps = text_has_lowercase and len(word) > 1 and word.isupper()
                tokens.append(Token(word, normal, "word", stretched, all_caps))
                position = match.end()
                continue

            # 4. Punctuation
            match = PUNCTUATION_PATTERN.match(text, position)
            if match:
                mark = match.group(0)
                normal = mark
                if mark == "…" or mark.startswith(".."):
                    normal = "..."
                tokens.append(Token(mark, normal, "punct"))
                position = match.end()
                continue

            # 5. Anything else: one character, plus any invisible emoji extras after it.
            end = position + 1
            while end < len(text) and text[end] in EMOJI_EXTRAS:
                if text[end] == "‍":
                    end += 2   # a "joiner" glues the next emoji on, e.g. 👨‍👩‍👧
                else:
                    end += 1
            end = min(end, len(text))
            piece = text[position:end]
            plain = remove_emoji_extras(piece)

            if plain in self.known_emoji:
                tokens.append(Token(piece, plain, "emoji"))
            elif plain[:1] in self.known_emoji:
                tokens.append(Token(piece, plain[:1], "emoji"))
            else:
                tokens.append(Token(piece, piece, "symbol"))
            position = end

        return tokens


def split_into_sentences(tokens):
    """
    Group token positions into sentences. Returns a list of lists of indexes,
    e.g. [[0, 1, 2, 3], [4, 5, 6]].
    """
    sentences = []
    current = []
    for index, token in enumerate(tokens):
        current.append(index)
        next_also_ends = index + 1 < len(tokens) and tokens[index + 1].ends_sentence()
        if token.ends_sentence() and not next_also_ends:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def tokens_to_text(tokens):
    """Rebuild lower-case text from tokens, e.g. "it's okay , i guess ." (used for phrase searches)."""
    parts = []
    for token in tokens:
        parts.append(token.normal)
    return " ".join(parts)
