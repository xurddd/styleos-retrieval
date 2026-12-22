"""Deterministic Okapi BM25 lexical baseline over canonical catalogue text."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "algo",
        "an",
        "and",
        "at",
        "con",
        "de",
        "del",
        "el",
        "en",
        "es",
        "for",
        "from",
        "give",
        "i",
        "in",
        "is",
        "la",
        "las",
        "like",
        "lo",
        "look",
        "los",
        "me",
        "my",
        "of",
        "on",
        "or",
        "para",
        "por",
        "que",
        "quiero",
        "show",
        "sin",
        "some",
        "something",
        "the",
        "to",
        "un",
        "una",
        "unos",
        "unas",
        "want",
        "wear",
        "with",
        "y",
    }
)


@dataclass(frozen=True, slots=True)
class LexicalHit:
    """Single BM25 ranking result with matched query tokens."""

    canonical_id: str
    score: float
    matched_terms: tuple[str, ...]


def tokenize_lexical(text: str) -> tuple[str, ...]:
    """Normalize text to ASCII lowercase alphanumeric tokens without basic stopwords."""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return tuple(
        token
        for token in _TOKEN_PATTERN.findall(ascii_text)
        if len(token) > 1 and token not in _STOPWORDS
    )


def product_lexical_text(product: Mapping[str, Any]) -> str:
    """Render searchable catalogue fields into one deterministic lexical string."""

    fields = (
        "product_name",
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "perceived_colour_master_name",
        "graphical_appearance_name",
        "detail_description",
    )
    return " ".join(str(product.get(field) or "") for field in fields)


class BM25Index:
    """Self-contained Okapi BM25 retriever aligned with canonical catalogue rows."""

    def __init__(
        self,
        canonical_ids: Sequence[str],
        documents: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not canonical_ids or len(canonical_ids) != len(documents):
            raise ValueError("canonical_ids and documents must be non-empty and aligned")
        if len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError("canonical_ids must be unique")
        self._ids = tuple(canonical_ids)
        self._k1 = k1
        self._b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._inverted: dict[str, list[int]] = {}
        df: Counter[str] = Counter()

        for idx, text in enumerate(documents):
            tokens = tokenize_lexical(text)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lengths.append(len(tokens))
            for term in counts:
                df[term] += 1
                self._inverted.setdefault(term, []).append(idx)

        total_docs = len(self._ids)
        avg_len = sum(self._doc_lengths) / total_docs if total_docs else 1.0
        self._avg_len = max(avg_len, 1.0)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_products(
        cls,
        canonical_ids: Sequence[str],
        products_by_id: Mapping[str, Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        documents = [product_lexical_text(products_by_id[cid]) for cid in canonical_ids]
        return cls(canonical_ids, documents, k1=k1, b=b)

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        eligibility: NDArray[np.bool_] | None = None,
    ) -> tuple[LexicalHit, ...]:
        """Return up to `limit` positive BM25 hits, optionally masked by eligibility."""

        if limit < 1:
            raise ValueError("limit must be positive")
        if eligibility is not None and (
            eligibility.shape != (len(self._ids),) or eligibility.dtype != np.bool_
        ):
            raise ValueError("eligibility mask shape or dtype is invalid")

        query_terms = tuple(dict.fromkeys(tokenize_lexical(query)))
        if not query_terms:
            return ()

        scores: dict[int, float] = {}
        matched: dict[int, list[str]] = {}
        for term in query_terms:
            postings = self._inverted.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx in postings:
                if eligibility is not None and not bool(eligibility[doc_idx]):
                    continue
                tf = self._doc_freqs[doc_idx][term]
                dl = self._doc_lengths[doc_idx]
                denom = tf + self._k1 * (1.0 - self._b + self._b * dl / self._avg_len)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (
                    tf * (self._k1 + 1.0) / denom
                )
                matched.setdefault(doc_idx, []).append(term)

        if not scores:
            return ()

        ordered = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._ids[item[0]]),
        )[:limit]
        return tuple(
            LexicalHit(
                canonical_id=self._ids[doc_idx],
                score=float(score),
                matched_terms=tuple(matched[doc_idx]),
            )
            for doc_idx, score in ordered
            if score > 0.0
        )
