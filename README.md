# Fuzzy Sentiment Analyzer

Sentiment analysis where the final decision is made by a **fuzzy logic system**.
It understands negation, intensifiers, emoji, neutral phrases and common forms of **sarcasm**,
and every result comes with a confidence score and a plain-English explanation.

```
$ python -m fuzzy_sentiment "Oh great, my flight got cancelled again."
Text:       Oh great, my flight got cancelled again.
Sentiment:  negative  (score -0.50)
Confidence: 0.50 (medium)
Sarcasm:    yes (0.94)
Why:        Wording is positive (polarity +0.60), driven by 'great' (+0.78), 'cancelled' (-0.25).
            Sarcasm detected (0.94): 'great' followed by 'cancelled again'; sarcastic phrase 'oh great';
            positive 'great' about bad situation 'cancelled again'. Strongest rule (0.62): sarcastic praise -> negative.
```

## Features

- **Fuzzy logic decision-making**: a Mamdani fuzzy inference system (fuzzify, apply rules, combine, defuzzify by centroid) turns five measurements of the text into a sentiment score and a confidence. All rules are readable and listed by `python -m fuzzy_sentiment --rules`.
- **Sarcasm detection that changes the result**: sarcastic praise ("I just love being stuck in traffic 🙄") is read as criticism, not just labelled.
- **Negation**: "not good" is flipped, "not very good" is milder than "not good", and "I don't think this is good" is handled (the negation reaches 4 words and stops at punctuation).
- **Intensifiers and softeners**: "very", "absolutely", "slightly", "kind of", ... multiply the next sentiment word.
- **Emoji and emoticons**: 😍 👍 💔 ❤️ :) :( <3 are all scored.
- **Neutral phrases**: "meh", "neither good nor bad", "it's okay, I guess", "mixed feelings", ...
- **Contrast**: in "great camera, but terrible battery" the part after "but" counts more.
- **Emphasis**: CAPITALS, stretched words ("sooo goood") and "!" make a word stronger.
- **Explanations**: a score and a reason for every token, and the fuzzy rules that fired.

## Installation

```bash
git clone https://github.com/VagifAlyv/Fuzzy-Sentiment-Analyzer.git
cd Fuzzy-Sentiment-Analyzer
pip install -r requirements.txt
```

The only dependency is [`vaderSentiment`](https://github.com/cjhutto/vaderSentiment), used for its word list.
The word list ships inside the package, so nothing is downloaded when the program runs.

## Usage

### In Python

```python
from fuzzy_sentiment import SentimentAnalyzer

analyzer = SentimentAnalyzer()
result = analyzer.analyze_sentiment("This product is absolutely amazing!")

print(result["sentiment"])     # very positive
print(result["confidence"])    # 0.83
print(result["explanation"])
```

The old import `from SentimentAnalyzer import SentimentAnalyzer` still works.

### From the command line

```bash
python -m fuzzy_sentiment "I'm not very happy with the service :("
python -m fuzzy_sentiment --details "sooo goood"    # also show token scores and fired rules
python -m fuzzy_sentiment --json "meh"              # the full result as JSON
python -m fuzzy_sentiment --demo                    # a set of example sentences
python -m fuzzy_sentiment --rules                   # all fuzzy variables and rules
cat reviews.txt | python -m fuzzy_sentiment         # one text per line
```

## Example output

`analyzer.analyze_sentiment("This product is absolutely amazing!")` returns (shortened):

```python
{
    "sentiment": "very positive",       # very negative / negative / slightly negative / neutral / ... / very positive
    "score": 0.822,                     # -1 to 1
    "confidence": 0.83,                 # 0 to 1
    "confidence_level": "high",         # high / medium / low / very low
    "explanation": "Wording is positive (polarity +0.85), driven by 'amazing' (+1.00). "
                   "Strongest rule (1.00): strong positive wording -> very positive.",
    "is_sarcastic": False,
    "sarcasm_confidence": 0.0,
    "sarcasm_reasons": [],
    "is_explicitly_neutral": False,
    "neutral_cues": [],
    "tokens": [
        {"token": "absolutely", "impact": 0.0, "reason": "intensifier (1.5x)"},
        {"token": "amazing", "impact": 1.0,
         "reason": "positive word (+0.70); changed by 'absolutely' (1.50x); exclamation emphasis (1 x '!')"},
        ...
    ],
    "fuzzy": {
        "inputs": {"polarity": 0.853, "sarcasm": 0.0, "mixedness": 0.0, "neutrality": 0.0, "evidence": 0.786},
        "fired_rules": [
            {"rule": "IF polarity IS very_positive AND sarcasm IS low THEN sentiment IS very_positive", "strength": 1.0},
            {"rule": "IF evidence IS strong AND mixedness IS low AND sarcasm IS low THEN certainty IS high", "strength": 1.0},
        ],
        ...
    },
}
```

## How it works

```
text
 │
 ├─ Tokenizer ......... words, emoji, emoticons, punctuation        (tokenizer.py)
 ├─ WordScorer ........ scores each token: negation, intensifiers,  (word_scorer.py)
 │                      phrases, "but", emphasis, neutral phrases
 │                      ─► polarity, mixedness, neutrality, evidence
 ├─ SarcasmDetector ... looks for sarcasm clues                     (sarcasm.py)
 │                      ─► sarcasm
 │
 └─ Fuzzy system ...... Fuzzifier ─► InferenceEngine ─► Defuzzifier  (fuzzy_logic.py, rules.py)
                        ─► sentiment score + certainty (= confidence)
```

### The five fuzzy inputs

| Input        | Range   | Meaning                                                        | Terms                                   |
|--------------|---------|----------------------------------------------------------------|-----------------------------------------|
| `polarity`   | -1 … 1  | how positive or negative the words are                         | very_negative … neutral … very_positive |
| `sarcasm`    | 0 … 1   | combined strength of the sarcasm clues                         | low, medium, high                       |
| `mixedness`  | 0 … 1   | 1 when positive and negative words are equally strong          | low, high                               |
| `neutrality` | 0 … 1   | strength of neutral phrases like "meh"                         | absent, present                         |
| `evidence`   | 0 … 1   | how much sentiment the text contains at all                    | weak, moderate, strong                  |

### The rules (a few examples)

```
IF polarity IS very_positive AND sarcasm IS low              THEN sentiment IS very_positive
IF polarity IS (positive OR very_positive) AND sarcasm IS high THEN sentiment IS negative
IF neutrality IS present AND polarity IS (slightly_negative OR neutral OR slightly_positive) THEN sentiment IS neutral
IF mixedness IS high AND sarcasm IS high                     THEN sentiment IS negative
IF evidence IS strong AND mixedness IS low AND sarcasm IS low THEN certainty IS high
IF sarcasm IS medium                                         THEN certainty IS low
```

Run `python -m fuzzy_sentiment --rules` to see all 24 rules and every membership function.

### Sarcasm clues

Each clue has a strength from 0 to 1, and they are combined with the probabilistic OR
(`1 - (1-a)(1-b)...`). The clues are:

- well-known sarcastic phrases ("yeah right", "thanks for nothing", "just what I needed")
- a positive word followed by bad news ("Great, my phone died again.")
- positive feelings about a bad situation ("I love being stuck in traffic"), after Riloff et al. (2013)
- "thanks" in an otherwise negative sentence
- praise that trails off ("Well, that was helpful...")
- eye-roll emoji 🙄 😒 🙃 😏 and slow clapping 👏👏
- stretched words ("suuure", "riiight")
- scare quotes around a positive word (the "helpful" support team)
- "?!"

## Project structure

```
fuzzy_sentiment/
    analyzer.py      SentimentAnalyzer: puts everything together
    fuzzy_logic.py   the fuzzy logic engine (shapes, rules, Fuzzifier, InferenceEngine, Defuzzifier)
    rules.py         the fuzzy variables and rules for sentiment
    word_scorer.py   scores every token and computes the fuzzy inputs
    sarcasm.py       sarcasm clues
    tokenizer.py     splits text into tokens
    word_lists.py    all words, phrases and emoji with their scores
    settings.py      every number you can tweak
    __main__.py      command line interface
SentimentAnalyzer.py kept for the old import; run it for a demo
tests/               pytest tests
```

## Configuration

Every number lives in `Settings` (see [settings.py](fuzzy_sentiment/settings.py)):

```python
from fuzzy_sentiment import SentimentAnalyzer, Settings

settings = Settings()
settings.negation_scope = 3                     # how far "not" reaches
settings.intensifiers["super"] = 1.5            # intensifier multipliers
settings.sarcasm_threshold = 0.6                # when to flag a text as sarcastic
settings.confidence_high = 0.8                  # confidence level limits
settings.extra_words = {"slay": 2.5}            # your own words (-4 to 4)
settings.extra_sarcastic_phrases = {"love that for you": 0.5}

analyzer = SentimentAnalyzer(settings)
```

To change the fuzzy rules or membership functions, edit [rules.py](fuzzy_sentiment/rules.py).

## Running the tests

```bash
pip install pytest
python -m pytest
```

## Limitations

- English only.
- It is rule-based, not a trained model, and has not been measured on a benchmark dataset.
  It does well on everyday reviews and comments, but it will miss sentiment that needs world
  knowledge or a lot of context.
- Sarcasm detection relies on surface clues. Subtle, deadpan sarcasm without any of the clues
  above will be read literally.
- Double negatives ("it's not that I don't like it") are not handled.

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgments

- The [VADER](https://github.com/cjhutto/vaderSentiment) sentiment lexicon (Hutto & Gilbert, 2014)
- Riloff et al. (2013), *Sarcasm as Contrast between a Positive Sentiment and Negative Situation*
- Mamdani & Assilian (1975), the fuzzy inference method used here
