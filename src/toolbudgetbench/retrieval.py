"""Deterministic lexical retrieval baselines."""

from __future__ import annotations

import math
from collections import Counter

from .schema import ToolSpec
from .tokenizer import cosine_sparse, tokenize


def rank_tools(query: str, tools: list[ToolSpec], *, compact: bool = False) -> list[tuple[ToolSpec, float]]:
    """Rank tools with a tiny TF-IDF retriever.

    This is intentionally dependency-free. It is a baseline, not a claim of
    state-of-the-art retrieval quality.
    """
    docs = [tokenize(tool.to_text(compact=compact)) for tool in tools]
    query_tokens = tokenize(query)
    doc_freq: Counter[str] = Counter()
    for doc in docs:
        doc_freq.update(set(doc))

    total_docs = max(len(docs), 1)

    def tfidf(tokens: list[str]) -> Counter[str]:
        counts: Counter[str] = Counter(tokens)
        weighted: Counter[str] = Counter()
        for token, count in counts.items():
            idf = math.log((1 + total_docs) / (1 + doc_freq.get(token, 0))) + 1.0
            weighted[token] = count * idf
        return weighted

    query_vec = tfidf(query_tokens)
    ranked = []
    for tool, doc in zip(tools, docs, strict=True):
        ranked.append((tool, cosine_sparse(query_vec, tfidf(doc))))
    ranked.sort(key=lambda item: (item[1], item[0].name), reverse=True)
    return ranked
