"""V1 research vocabulary from the parent POC, not a production policy."""

import re

WORDS = ("fuck", "fucking", "shit", "bitch", "asshole", "damn")
# The two related forms share an acoustic class. Keep the original spelling
# in each manifest for error analysis.
CLASSES = ("background", "fuck", "shit", "bitch", "asshole", "damn")
LABEL = {w: CLASSES.index(w if w != "fucking" else "fuck") for w in WORDS}
RATE = 16000


def words(text):
    return re.findall("[a-z]+(?:'[a-z]+)*", text.lower())
