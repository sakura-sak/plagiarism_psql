"""Начальная форма слова для лексического сравнения.

Сначала Natasha (razdel + pymorphy3). Если библиотеки не установлены,
остаются сами слова длиннее двух букв: поиск не падает.
"""

from __future__ import annotations

import re
from collections import Counter

from cascade import STOPWORDS

_morph = None
_morph_failed = False


def _analyzer():
    global _morph, _morph_failed
    if _morph_failed:
        return None
    if _morph is None:
        try:
            from pymorphy3 import MorphAnalyzer

            _morph = MorphAnalyzer()
        except Exception:
            _morph_failed = True
            return None
    return _morph


def lemma_counts(text: str) -> Counter:
    analyzer = _analyzer()
    counts: Counter = Counter()
    if analyzer is not None:
        from razdel import tokenize

        pieces = [token.text for token in tokenize(text or "")]
    else:
        pieces = re.findall(r"[a-zA-Zа-яА-ЯёЁ]+", text or "")
    for piece in pieces:
        word = piece.lower().replace("ё", "е")
        if not re.fullmatch(r"[a-zа-я]{3,}", word) or word in STOPWORDS:
            continue
        lemma = word
        if analyzer is not None:
            parsed = analyzer.parse(word)
            if parsed:
                lemma = parsed[0].normal_form.replace("ё", "е")
        if len(lemma) < 3 or lemma in STOPWORDS:
            continue
        counts[lemma] += 1
    return counts


def lemma_set(text: str) -> set[str]:
    return set(lemma_counts(text))
