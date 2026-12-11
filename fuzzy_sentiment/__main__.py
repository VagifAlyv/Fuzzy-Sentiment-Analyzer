"""
Run the analyzer from the command line.

    python -m fuzzy_sentiment "This product is absolutely amazing!"
    python -m fuzzy_sentiment --details "I'm not very happy :("
    python -m fuzzy_sentiment --json "Oh great, my flight got cancelled again."
    python -m fuzzy_sentiment --demo
    python -m fuzzy_sentiment --rules
    python -m fuzzy_sentiment                 (no text: type sentences one by one)
"""

import argparse
import json
import sys

from .analyzer import SentimentAnalyzer

DEMO_SENTENCES = [
    "This product is absolutely amazing!",
    "I absolutely love this product!",
    "This is the worst experience ever.",
    "Thanks for nothing!!!",
    "Well, that was helpful...",
    "Oh great, my flight got cancelled again.",
    "I just love being stuck in traffic for two hours 🙄",
    "Great job!",
    "The food was not bad at all.",
    "The camera is great but the battery life is terrible.",
    "It's okay, I guess.",
    "Could be better.",
    "Neither good nor bad.",
    "I'm not very happy with the service :(",
    "You deserve flowers for that ❤️",
    "The meeting is at 3pm in room 4.",
]


def print_result(result, show_details):
    print("Text:       " + result["text"])
    print("Sentiment:  %s  (score %+.2f)" % (result["sentiment"], result["score"]))
    print("Confidence: %.2f (%s)" % (result["confidence"], result["confidence_level"]))

    if result["is_sarcastic"]:
        print("Sarcasm:    yes (%.2f)" % result["sarcasm_confidence"])
    elif result["sarcasm_reasons"]:
        print("Sarcasm:    possible (%.2f)" % result["sarcasm_confidence"])

    print("Why:        " + result["explanation"])

    if show_details:
        print("Tokens:")
        for token in result["tokens"]:
            print("  %-14s %+.2f  %s" % (token["token"], token["impact"], token["reason"]))

        print("Fuzzy inputs:")
        for name, value in result["fuzzy"]["inputs"].items():
            print("  %-11s %.2f" % (name, value))

        print("Rules that fired:")
        for fired in result["fuzzy"]["fired_rules"]:
            print("  %.2f  %s" % (fired["strength"], fired["rule"]))


def print_rules(analyzer):
    knowledge_base = analyzer.knowledge_base

    print("VARIABLES")
    all_variables = list(knowledge_base.inputs.values()) + list(knowledge_base.outputs.values())
    for variable in all_variables:
        print("\n%s  (from %g to %g)" % (variable.name, variable.minimum, variable.maximum))
        for term_name, shape in variable.terms.items():
            print("  %-18s %r" % (term_name, shape))

    print("\nRULES")
    number = 1
    for rule in knowledge_base.rules:
        print("R%02d  %s" % (number, rule))
        number += 1


def interactive(analyzer, show_details):
    """Keep asking for sentences until the user types 'quit' (or presses Ctrl+C / Ctrl+D)."""
    print("Type a sentence and press Enter to analyse it.")
    print("Type 'details' to switch the detailed view on or off, and 'quit' to stop.")
    while True:
        try:
            text = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        command = text.strip().lower()
        if command in ("quit", "exit", "q"):
            break
        if command == "details":
            show_details = not show_details
            if show_details:
                print("Detailed view is on.")
            else:
                print("Detailed view is off.")
            continue
        if not command:
            continue

        print()
        print_result(analyzer.analyze_sentiment(text), show_details)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="fuzzy_sentiment", description="Fuzzy logic sentiment analysis.")
    parser.add_argument("text", nargs="*", help="the text to analyse (if left out, lines are read from input)")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--details", action="store_true", help="also show token scores and the rules that fired")
    parser.add_argument("--demo", action="store_true", help="analyse some example sentences")
    parser.add_argument("--rules", action="store_true", help="print the fuzzy variables and rules")
    args = parser.parse_args(arguments)

    analyzer = SentimentAnalyzer()

    if args.rules:
        print_rules(analyzer)
        return 0

    # Decide which texts to analyse.
    if args.demo:
        texts = DEMO_SENTENCES
    elif args.text:
        texts = [" ".join(args.text)]
    elif not sys.stdin.isatty():
        texts = []
        for line in sys.stdin:
            if line.strip():
                texts.append(line.rstrip("\n"))
    else:
        interactive(analyzer, args.details)
        return 0

    results = analyzer.analyze_batch(texts)

    if args.json:
        if len(results) == 1:
            print(json.dumps(results[0], indent=2, ensure_ascii=False))
        else:
            print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for number, result in enumerate(results):
            if number > 0:
                print()
            print_result(result, args.details)
    return 0


if __name__ == "__main__":
    sys.exit(main())
