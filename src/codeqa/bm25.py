"""Keyword index: a code-aware tokenizer and Okapi BM25.

The tokenizer keeps every identifier whole and also emits its parts, so both
``parse_config`` and the words ``parse`` and ``config`` find ``parse_config``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Dropped from questions only: these are too common in prose to carry meaning.
QUERY_STOPWORDS = frozenset(
    """a an and are as at be by can could do does did for from has have how i in is it its of on
    or should that the their there this to used uses using was we what when where which who why
    will with would you my our me find show tell explain code function method class file
    implemented implementation defined work works happen happens get gets""".split()
)


def split_identifier(identifier: str) -> list[str]:
    """``parseHTTPResponse_v2`` -> ``["parse", "http", "response", "v", "2"]``."""
    parts: list[str] = []
    for piece in identifier.split("_"):
        parts.extend(match.lower() for match in _CAMEL.findall(piece))
    return parts


def stem(token: str) -> str:
    """Fold common English endings so ``reported``, ``reporting`` and ``reports`` meet ``report``.

    Deliberately crude: it only has to treat code and questions the same way.
    """
    size = len(token)
    if size > 5 and token.endswith("ing"):
        token = token[:-3]
    elif size > 4 and token.endswith("ed"):
        token = token[:-2]
    elif size > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    elif size > 4 and token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    elif size > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    if len(token) < size and len(token) > 3 and token[-1] == token[-2] and token[-1] not in "lsz":
        token = token[:-1]  # embedd -> embed, runn -> run
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]  # save and saved both become sav
    return token


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _IDENTIFIER.findall(text):
        whole = word.lower()
        if len(whole) > 1:
            tokens.append(stem(whole))
        parts = split_identifier(word)
        if len(parts) > 1:
            tokens.extend(stem(part) for part in parts if len(part) > 1)
    return tokens


_STEMMED_STOPWORDS = QUERY_STOPWORDS | {stem(word) for word in QUERY_STOPWORDS}


def tokenize_query(text: str) -> list[str]:
    tokens = [token for token in tokenize(text) if token not in _STEMMED_STOPWORDS]
    return tokens or tokenize(text)


def document_tokens(text: str, symbol: str, path: str) -> list[str]:
    """Tokens for a chunk; the symbol name counts three times and the path once."""
    return tokenize(text) + tokenize(symbol) * 3 + tokenize(path)


class BM25:
    def __init__(self, documents: Iterable[tuple[str, Sequence[str]]], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, tokens in documents:
            index = len(self.ids)
            self.ids.append(doc_id)
            self.lengths.append(len(tokens))
            for token, frequency in Counter(tokens).items():
                self.postings.setdefault(token, []).append((index, frequency))
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query_tokens: Sequence[str], limit: int = 10) -> list[tuple[str, float]]:
        scores: dict[int, float] = {}
        total = len(self.ids)
        for token in set(query_tokens):
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, frequency in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.average_length or 1))
                scores[index] = scores.get(index, 0.0) + idf * frequency * (self.k1 + 1) / (frequency + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))
        return [(self.ids[index], score) for index, score in ranked[:limit]]

    def containing(self, token: str) -> list[str]:
        """Ids of every document that contains ``token``."""
        return [self.ids[index] for index, _ in self.postings.get(stem(token.lower()), [])]
