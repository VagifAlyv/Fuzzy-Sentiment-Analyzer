"""
Kept so that old code still works:

    from SentimentAnalyzer import SentimentAnalyzer

The real code lives in the fuzzy_sentiment/ folder.
Run this file to see a demo:  python SentimentAnalyzer.py
"""

from fuzzy_sentiment import FuzzySentimentAnalyzer, SentimentAnalyzer, Settings
from fuzzy_sentiment.__main__ import main

if __name__ == "__main__":
    main(["--demo"])
