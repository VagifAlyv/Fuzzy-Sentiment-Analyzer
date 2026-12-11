"""
All the words, phrases and emoji the analyzer knows about.

Scores ("valences") use the same scale as the VADER lexicon:
    -4 = extremely negative,  0 = neutral,  +4 = extremely positive

The big VADER word list (about 7,500 words) comes from the `vaderSentiment`
package. It ships inside the package, so nothing is downloaded at runtime.
"""

# ---------------------------------------------------------------------------
# Loading the VADER lexicon
# ---------------------------------------------------------------------------

# We only want to load VADER once, so we remember it here after the first time.
_vader_lexicon = None
_vader_emojis = None


def _load_vader():
    global _vader_lexicon, _vader_emojis

    if _vader_lexicon is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError:
            raise ImportError("Please install the lexicon package first:  pip install vaderSentiment")

        vader = SentimentIntensityAnalyzer()
        _vader_lexicon = vader.lexicon   # word -> score, e.g. "good" -> 1.9
        _vader_emojis = vader.emojis     # emoji -> description, e.g. "😂" -> "face with tears of joy"


def load_lexicon():
    """Return a fresh copy of the VADER lexicon with our own changes applied."""
    _load_vader()
    lexicon = dict(_vader_lexicon)

    # These words have a score in VADER, but they are often NOT about feelings:
    #   "no" is a negation, "kind of" softens, "pretty bad" intensifies,
    #   "Well, ..." starts a sentence, "looks like rain" is not liking anything.
    # We handle them with special rules instead (see CONTEXT_WORDS below).
    for word in ["no", "kind", "pretty", "super", "well", "like"]:
        if word in lexicon:
            del lexicon[word]

    # Add our own words or change VADER's scores.
    for word, score in EXTRA_WORDS.items():
        lexicon[word] = score

    return lexicon


def load_emoji_descriptions():
    """Return a dictionary: emoji -> short English description."""
    _load_vader()
    return dict(_vader_emojis)


# Words we add to (or change in) the VADER lexicon.
EXTRA_WORDS = {
    "genius": 2.0,
    "deserve": 1.0,
    "flowers": 1.0,
    "recommended": 1.8,
    "decent": 1.0,
    "mediocre": -1.2,
    "crashed": -1.5,
    "crashes": -1.5,
    "broken": -1.8,
    "unusable": -2.5,
    "refund": -0.8,
    "overpriced": -1.8,
    "flawless": 3.0,
    "sure": 0.6,
    "yeah": 0.6,
}

# Words that only count as sentiment in the right context.
# For example "like" counts in "I like it" but not in "it looks like rain".
CONTEXT_WORDS = {
    "like": 1.5,
    "pretty": 2.2,   # "a pretty view"   (but "pretty bad" -> intensifier)
    "kind": 2.4,     # "a kind nurse"    (but "kind of"    -> softener)
    "super": 2.9,    # "super!"          (but "super slow" -> intensifier)
    "well": 1.1,     # "works well"      (but "Well, ..."  -> just a filler word)
}

# "like" only counts when one of these words comes right before it.
WORDS_BEFORE_LIKE = [
    "i", "we", "you", "they", "really", "totally", "would", "do", "don't", "didn't",
    "doesn't", "i'd", "we'd", "definitely", "also", "still", "actually", "just",
]

# ---------------------------------------------------------------------------
# Negations, intensifiers and contrast words
# ---------------------------------------------------------------------------

# A negation flips the next few words: "not good" becomes negative.
NEGATIONS = [
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "nowhere",
    "without", "cannot", "hardly", "barely", "scarcely", "aint", "ain't",
]


def is_negation(word):
    # Any word ending in "n't" is a negation too: don't, isn't, wasn't, ...
    return word in NEGATIONS or word.endswith("n't")


# Intensifiers multiply the score of the next sentiment word.
# A number above 1 makes it stronger ("very good"),
# a number below 1 makes it weaker ("slightly good").
INTENSIFIERS = {
    # stronger
    "absolutely": 1.5, "completely": 1.4, "deeply": 1.3, "especially": 1.15,
    "exceptionally": 1.4, "extremely": 1.5, "highly": 1.3, "incredibly": 1.5,
    "insanely": 1.4, "most": 1.2, "particularly": 1.15, "pretty": 1.1, "quite": 1.1,
    "really": 1.25, "remarkably": 1.3, "ridiculously": 1.4, "so": 1.25, "super": 1.3,
    "terribly": 1.4, "too": 1.2, "totally": 1.3, "truly": 1.25, "utterly": 1.5,
    "very": 1.3, "awfully": 1.3, "real": 1.15,
    # weaker
    "slightly": 0.6, "somewhat": 0.7, "kinda": 0.7, "sorta": 0.7, "marginally": 0.6,
    "mildly": 0.6, "fairly": 0.85, "partly": 0.7, "relatively": 0.85, "rather": 0.9,
}

# Intensifiers that are more than one word long.
INTENSIFIER_PHRASES = {
    "kind of": 0.7,
    "sort of": 0.7,
    "a bit": 0.7,
    "a little": 0.7,
    "a little bit": 0.65,
    "so much": 1.3,
}

# In "X but Y", the part after "but" matters more than the part before it.
CONTRAST_WORDS = ["but", "however", "nevertheless", "nonetheless"]

# In "Although X, Y", the "although" part matters less.
CONCESSIVE_WORDS = ["although", "though", "despite", "while", "whilst"]

# ---------------------------------------------------------------------------
# Phrases with their own score (they replace the scores of their words)
# ---------------------------------------------------------------------------
# For example "could be better" contains the positive word "better", but the
# phrase as a whole is a mild complaint.
# A score of 0 means "this phrase is not about sentiment" (e.g. "not only").

PHRASES = {
    "could be better": -1.0,
    "could have been better": -1.2,
    "could've been better": -1.2,
    "could be worse": 0.6,
    "couldn't be happier": 3.2,
    "could not be happier": 3.2,
    "couldn't be better": 3.0,
    "could not be better": 3.0,
    "can't wait": 2.0,
    "cannot wait": 2.0,
    "can't complain": 1.2,
    "no problem": 1.2,
    "no problems": 1.0,
    "no complaints": 1.5,
    "no issues": 1.2,
    "not only": 0.0,
    "no doubt": 0.5,
    "thanks for nothing": -2.5,
    "waste of time": -2.5,
    "waste of money": -2.5,
    "rip off": -2.5,
    "let down": -2.0,
    "fell apart": -2.0,
    "falls apart": -2.0,
    "stopped working": -2.0,
    "broke down": -1.8,
    "worth it": 1.8,
    "worth every penny": 2.5,
    "not worth it": -1.8,
    "piece of junk": -2.5,
    "piece of crap": -2.8,
    "over the moon": 3.0,
    "not bad at all": 2.0,
    "not too bad": 1.2,
    "pain in the neck": -2.0,
    "nothing special": -0.5,
    "go wrong": -1.0,
    "what could possibly go wrong": 0.0,
}

# ---------------------------------------------------------------------------
# Neutral phrases
# ---------------------------------------------------------------------------
# Each entry is: (regular expression, strength from 0 to 1, name to show the user)
#
# Quick regex reminder:
#   \b        a word boundary, so "ok" does not match inside "book"
#   (?:a|b)   either "a" or "b"
#   .{0,40}?  up to 40 characters of anything

NEUTRAL_PHRASES = [
    (r"\bneither\b.{0,40}?\bnor\b(?: [\w'-]+)?", 0.9, "neither ... nor"),
    (r"\bnot (?:really )?(?:good|bad|great|terrible|positive|negative|happy|sad|love|hate|like|dislike)"
     r" or (?:good|bad|great|terrible|positive|negative|happy|sad|love|hate|like|dislike)\b", 0.85, "not X or Y"),
    (r"\bmeh\b", 0.9, "meh"),
    (r"\bso-so\b|\bso so\b", 0.9, "so-so"),
    (r"\bmixed feelings\b", 0.9, "mixed feelings"),
    (r"\bon the fence\b", 0.8, "on the fence"),
    (r"\bno (?:strong )?opinion\b", 0.9, "no opinion"),
    (r"\bindifferent\b", 0.8, "indifferent"),
    (r"\bneutral\b", 0.8, "neutral"),
    (r"\bundecided\b", 0.7, "undecided"),
    (r"\bmiddle of the road\b", 0.8, "middle of the road"),
    (r"\btake it or leave it\b", 0.8, "take it or leave it"),
    (r"\bnot sure how i feel\b", 0.8, "not sure how I feel"),
    (r"\b(?:not sure|unsure)\b", 0.5, "not sure"),
    (r"\bnothing special\b", 0.7, "nothing special"),
    (r"\b(?:average|ordinary|unremarkable)\b", 0.6, "average"),
    (r"\b(?:it's|it is|it was|that's|that is|was|is) (?:just |only )?(?:ok|okay|fine|alright|all right)\b",
     0.55, "it's okay"),
    (r"\bi guess\b", 0.4, "I guess"),
    (r"\bwhatever\b", 0.4, "whatever"),
]

# ---------------------------------------------------------------------------
# Sarcasm
# ---------------------------------------------------------------------------

# Phrases that are usually sarcastic, with how strongly they suggest sarcasm (0 to 1).
SARCASTIC_PHRASES = {
    "yeah right": 0.75,
    "thanks for nothing": 0.85,
    "oh great": 0.6,
    "oh joy": 0.7,
    "oh wonderful": 0.65,
    "oh perfect": 0.65,
    "oh fantastic": 0.6,
    "oh brilliant": 0.6,
    "oh lovely": 0.55,
    "oh goody": 0.7,
    "oh how wonderful": 0.7,
    "just what i needed": 0.65,
    "just what we needed": 0.65,
    "just great": 0.55,
    "just perfect": 0.5,
    "just peachy": 0.75,
    "just wonderful": 0.5,
    "just fantastic": 0.5,
    "big surprise": 0.6,
    "what a surprise": 0.55,
    "color me surprised": 0.8,
    "colour me surprised": 0.8,
    "who would have thought": 0.4,
    "who would've thought": 0.4,
    "my hero": 0.5,
    "aren't you special": 0.8,
    "nice going": 0.55,
    "way to go genius": 0.8,
    "nice one genius": 0.75,
    "thanks a lot": 0.3,
    "thanks a bunch": 0.35,
    "slow clap": 0.8,
    "said no one ever": 0.9,
    "as if": 0.45,
    "what could possibly go wrong": 0.85,
    "because that always works": 0.8,
    "because that worked so well": 0.8,
    "that went well": 0.45,
    "that went great": 0.45,
    "real smooth": 0.6,
    "smooth move": 0.6,
    "whoop de doo": 0.9,
    "whoop-de-doo": 0.9,
    "be still my heart": 0.7,
    "how original": 0.7,
    "how convenient": 0.5,
    "genius idea": 0.5,
    "genius plan": 0.5,
    "wow just wow": 0.4,
    "of course it did": 0.55,
    "love that for me": 0.5,
    "sure jan": 0.9,
}

# Positive words that often START a sarcastic sentence: "Great, the train is late again."
SARCASTIC_OPENERS = [
    "great", "perfect", "wonderful", "fantastic", "awesome", "lovely", "brilliant", "nice",
    "terrific", "super", "excellent", "marvelous", "marvellous", "splendid", "fabulous", "yay",
    "sweet", "cool", "amazing",
]

# Filler words that can come before an opener: "Oh, great." / "Well, that was helpful."
FILLER_OPENERS = ["well", "oh", "wow", "gee", "golly", "ah"]

# Words that sound sarcastic when stretched out: "suuure", "riiight".
STRETCHABLE_WORDS = [
    "sure", "right", "yeah", "yes", "ok", "okay", "totally", "really", "clearly", "obviously",
    "great", "nice", "wow", "wonderful", "perfect", "fun",
]
# The most sarcastic ones when stretched.
AFFIRMATIONS = ["sure", "right", "yeah", "yes", "ok", "okay", "totally", "clearly", "obviously"]

# Positive "feeling" words, for sentences like "I love being stuck in traffic".
FEELING_WORDS = [
    "love", "loved", "loving", "adore", "enjoy", "enjoyed", "like", "thrilled", "delighted",
    "glad", "happy", "excited", "favorite", "favourite", "best", "great", "awesome", "wonderful",
    "fantastic", "perfect", "nice", "lovely", "fun", "brilliant", "amazing",
    "thanks", "thank", "appreciate", "appreciated",
]

# Situations that are bad even though they contain no negative word.
# Idea from Riloff et al. (2013): sarcasm is often "positive words + bad situation".
BAD_SITUATIONS = [
    r"stuck in (?:traffic|line|a meeting|meetings|an elevator|a lift)",
    r"(?:put )?on hold",
    r"wait(?:ing|ed)?(?: in line)? for (?:\d+|an?|two|three|four|five|six|several|hours|ages)\b",
    r"for (?:\d+|two|three|four|five|six|several) (?:more )?hours",
    r"(?:another|a|the) monday\b",
    r"monday morning",
    r"at (?:[1-5]|three|four|five) ?am\b",
    r"work(?:ing)? (?:on|over|through) (?:the|my) weekend",
    r"work(?:ing)? (?:late|overtime|a double)",
    r"(?:flat|dead|empty) (?:tire|tyre|battery)",
    r"out of (?:battery|gas|petrol|coffee|money)",
    r"no (?:wifi|wi-fi|internet|signal|power|hot water|sleep)",
    r"(?:crashed|froze|died|broke|failed|cancelled|canceled|delayed|lost|lagged) (?:again|once again|yet again)",
    r"(?:flight|train|bus) (?:was |got |is |has been )?(?:cancelled|canceled|delayed)",
    r"(?:being|getting|got) (?:ignored|yelled at|sick|fired|dumped|stuck|rained on|stood up)",
    r"(?:missed|miss) (?:the|my) (?:bus|train|flight)",
    r"(?:spilled|spilt) (?:coffee|my coffee|wine)",
    r"(?:parking|speeding) ticket",
    r"rain(?:ing|ed)? (?:all day|on my)",
    r"traffic jam",
    r"(?:car|laptop|phone|computer|printer) (?:broke|died|crashed|froze)",
    r"(?:breaking|ruining|wrecking|crashing|losing|destroying|ignoring|deleting|scratching|denting)"
    r" (?:my|our|the|his|her|their)",
    r"hung up on (?:me|us)",
    r"(?:left|kept) (?:me|us) waiting",
    r"(?:homework|paperwork|taxes|chores) (?:all|on a|on my)",
]

# Emoji that usually mean sarcasm or an eye-roll, with their strength.
SARCASTIC_EMOJI = {"🙄": 0.55, "😒": 0.45, "🙃": 0.45, "😏": 0.35}

# ---------------------------------------------------------------------------
# Emoji scores
# ---------------------------------------------------------------------------
# For other emoji we score the words in their description instead
# (for example "red heart" -> "heart").

EMOJI_SCORES = {
    "😂": 2.0, "🤣": 2.2, "😍": 3.0, "🥰": 3.0, "😊": 2.4, "🙂": 1.0, "😀": 2.2, "😃": 2.2, "😄": 2.4,
    "❤": 3.0, "💕": 2.8, "💖": 2.8, "👍": 2.0, "👏": 1.5, "🔥": 2.0, "💯": 2.0, "🎉": 2.4, "✨": 1.2,
    "😢": -2.0, "😭": -2.0, "😞": -2.0, "😔": -1.8, "🙁": -1.5, "☹": -2.0, "😡": -3.0, "😠": -2.6,
    "🤬": -3.2, "🤮": -2.8, "🤢": -2.4, "👎": -2.0, "💔": -2.6, "😤": -1.8, "😩": -2.0, "😫": -2.0,
    "🙄": -1.2, "😒": -1.5, "🙃": -0.4, "😏": -0.3, "😐": 0.0, "😑": -0.3, "🤔": 0.0, "💀": 0.0,
}
