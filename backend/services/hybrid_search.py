"""Lightweight pure-Python BM25Okapi and Reciprocal Rank Fusion (RRF) helpers."""

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

# Preserves acronyms, version numbers, dotted section IDs (e.g. 7.3), and hyphenated terms.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_SPLIT_SUBTOKEN_RE = re.compile(r"[._-]+")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
        "it", "me", "of", "on", "or", "please", "tell", "that", "the", "this", "to", "was",
        "were", "what", "when", "where", "which", "who", "why", "with", "about", "explain",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for lexical search while keeping technical IDs and compound terms."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        # Also index sub-tokens so 'yolo-capsnet' matches both 'yolo-capsnet' and 'capsnet'.
        parts = _SPLIT_SUBTOKEN_RE.split(raw)
        if len(parts) > 1:
            for part in parts:
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def bm25_rank_chunks(
    query: str,
    chunks: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 20,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Score and rank chunks with BM25Okapi.

    Each chunk dict must contain 'key' and 'text'. Returns top_k (key, score) pairs
    with score > 0 sorted by score descending (tie-broken by key).
    """
    if top_k <= 0 or not chunks:
        return []

    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    doc_tfs: list[tuple[str, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0

    for chunk in chunks:
        tokens = tokenize_for_bm25(str(chunk.get("text") or ""))
        if not tokens:
            continue
        tf = Counter(tokens)
        doc_len = len(tokens)
        doc_tfs.append((str(chunk["key"]), tf, doc_len))
        total_len += doc_len
        for term in tf:
            df[term] += 1

    num_docs = len(doc_tfs)
    if num_docs == 0:
        return []

    avgdl = total_len / num_docs
    unique_query_terms = set(query_tokens)
    idf: dict[str, float] = {
        term: math.log(((num_docs - df[term] + 0.5) / (df[term] + 0.5)) + 1.0)
        for term in unique_query_terms
        if df[term] > 0
    }
    if not idf:
        return []

    scored: list[tuple[str, float]] = []
    for key, tf, doc_len in doc_tfs:
        score = 0.0
        norm = k1 * (1.0 - b + b * (doc_len / avgdl)) if avgdl > 0 else k1
        for term, term_idf in idf.items():
            freq = tf.get(term, 0)
            if freq > 0:
                score += term_idf * (freq * (k1 + 1.0)) / (freq + norm)
        if score > 0.0:
            scored.append((key, score))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists using Reciprocal Rank Fusion (RRF).

    Score(doc) = sum_i(weight_i / (k + rank_i)) with 1-indexed ranks.
    """
    if not ranked_lists:
        return []
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    resolved_weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}

    for ranked, weight in zip(ranked_lists, resolved_weights):
        if weight <= 0:
            continue
        seen_in_list: set[str] = set()
        rank = 1
        for doc_key in ranked:
            if doc_key in seen_in_list:
                continue
            seen_in_list.add(doc_key)
            scores[doc_key] = scores.get(doc_key, 0.0) + (weight / (k + rank))
            rank += 1

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
