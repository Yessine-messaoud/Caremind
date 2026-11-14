"""Okapi BM25 in pure Python (the corpus is a few hundred chunks).

Unlike PostgreSQL's `ts_rank_cd`, BM25 weights terms by inverse document frequency, so
words present in every material sheet ("laver", "sécher") count little.

Tokenisation: lowercase, accents removed, French and English stop words dropped, and a
light plural stemming (trailing s/x on words of 5+ letters).
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from caremind.text import normalize

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS_TEXT = """
a au aux avec ce ces cet cette d de des du elle en est et il ils je l la le les leur
leurs lui ma mais me mes mon ne nos notre nous on ou par pas pour qu que qui sa se
ses son sont sur ta te tes ton tu un une vos votre vous y faut peut comment quoi
quel quelle quels quelles faire fait dois doit puis peux the an and or of to in at
for with without is are be can do does how what which my your it its i should from
by this that these those
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORD_RE.findall(normalize(text)):
        if word in STOPWORDS or len(word) < 2:
            continue
        if len(word) >= 5 and word[-1] in "sx":
            word = word[:-1]
        tokens.append(word)
    return tokens


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for counts in self.docs:
            df.update(counts.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        out = []
        for counts, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1.0))
            out.append(
                sum(
                    self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                    for t in terms
                    if t in counts
                )
            )
        return out

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Indices of documents with a positive score, best first."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda x: (-x[1], x[0]))
