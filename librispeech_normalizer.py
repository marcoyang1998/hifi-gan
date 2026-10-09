#!/usr/bin/env python3
"""LibriSpeech-style text normalization for WER scoring.

LibriSpeech reference transcripts are upper-cased, contain no punctuation
except intra-word apostrophes (e.g. O'CLOCK, DON'T), split hyphenated
compounds into separate words (WELL DISPOSED), and spell numbers out in
full (ELEVEN, not 11). Whisper-large-v3 emits mixed case, punctuation, and
digits, so to compute a fair WER we push both the hypothesis and the
reference through the exact same normalization into that canonical form.
"""

import re

from num2words import num2words

# Whisper (and some manifests) use unicode quotes; fold them to ASCII '.
_QUOTES = {
    "‘": "'",  # left single quote
    "’": "'",  # right single quote / apostrophe
    "ʼ": "'",  # modifier letter apostrophe
    "`": "'",  # backtick
    "´": "'",  # acute accent
}

_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d)")
_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_CARDINAL = re.compile(r"\d+")
# After upper-casing, keep only A-Z, apostrophe, and spaces; everything else
# (punctuation, leftover digits, symbols) collapses to a space.
_NON_WORD = re.compile(r"[^A-Z' ]+")


def _num2words_safe(digits, **kw):
    """num2words, but a degenerate ASR output must not kill a whole eval.

    num2words raises OverflowError above 10**306. Real transcripts never go
    near that, but Whisper hallucinating on babble does: evaluating a DiT
    checkpoint at 4% of training (SIM 0.034, below the 0.082 different-speaker
    floor) produced a 300+ digit run and took the entire WER job down with it,
    twice, until the watcher gave up on that curve point.

    Falling back to the raw digits is not a silent fudge -- `_NON_WORD` strips
    bare digits a few lines later anyway, so an unspellable number is dropped,
    which is the only sane reading of a hallucinated 300-digit integer. This
    cannot change any legitimate transcript's score.
    """
    try:
        return num2words(int(digits), **kw)
    except (OverflowError, ValueError):
        return digits


def _spell_numbers(text):
    text = _THOUSANDS_COMMA.sub("", text)
    text = _ORDINAL.sub(lambda m: _num2words_safe(m.group(1), to="ordinal"), text)
    text = _CARDINAL.sub(lambda m: _num2words_safe(m.group(0)), text)
    return text


def normalize_text(text):
    """Return `text` in canonical LibriSpeech scoring form (may be empty)."""
    if not text:
        return ""
    for bad, good in _QUOTES.items():
        text = text.replace(bad, good)
    text = _spell_numbers(text)
    text = text.upper()
    text = _NON_WORD.sub(" ", text)
    # Drop stray leading/trailing apostrophes (quote artifacts like 'SECURE)
    # while preserving intra-word ones (O'CLOCK, DON'T).
    tokens = [token.strip("'") for token in text.split()]
    return " ".join(token for token in tokens if token)


if __name__ == "__main__":  # quick self-check
    samples = [
        ("It was 11 o'clock.", "IT WAS ELEVEN O'CLOCK"),
        ("Well-disposed “friends”, indeed!", "WELL DISPOSED FRIENDS INDEED"),
        ("The 3rd of May, 1999.", None),
    ]
    for raw, expected in samples:
        got = normalize_text(raw)
        flag = "" if expected is None else ("  OK" if got == expected else "  MISMATCH")
        print(f"{raw!r} -> {got!r}{flag}")
