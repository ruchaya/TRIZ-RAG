"""Reference implementation of the retrieval method described in the manuscript.

This module documents the final algorithmic choices. It is not asserted to be a byte-for-byte
copy of every historical exploratory development script.
"""
from __future__ import annotations
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"[\w-]{2,}", re.UNICODE)

def build_text(title: str, abstract: str = "", extra: str = "") -> str:
    title = title or ""
    return " ".join([title, title, title, abstract or "", extra or ""]).strip()

def tokenizer(text: str):
    return TOKEN_RE.findall((text or "").lower())

def fit_retriever(doc_texts, n_components=384, random_state=42):
    tfidf = TfidfVectorizer(
        tokenizer=tokenizer,
        token_pattern=None,
        ngram_range=(1, 2),
        sublinear_tf=True,
        smooth_idf=True,
        norm='l2',
        lowercase=False,
    )
    X = tfidf.fit_transform(doc_texts)
    k = min(n_components, max(1, min(X.shape) - 1))
    svd = TruncatedSVD(n_components=k, random_state=random_state)
    X_svd = normalize(svd.fit_transform(X))
    return tfidf, X, svd, X_svd

def rank_query(query, tfidf, X, svd, X_svd, top_channel=50, rrf_k=60, final_k=10):
    q = tfidf.transform([query])
    lex = (X @ q.T).toarray().ravel()
    q_svd = normalize(svd.transform(q))
    lat = (X_svd @ q_svd.T).ravel()
    lex_idx = np.argsort(-lex)[:top_channel]
    lat_idx = np.argsort(-lat)[:top_channel]
    fused = {}
    for ranking in (lex_idx, lat_idx):
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(fused, key=lambda i: (-fused[i], i))[:final_k]
    return [(int(i), float(fused[i]), float(lex[i]), float(lat[i])) for i in ordered]

def evidence_span(query: str, title: str, abstract: str, length=500, pre=160):
    source = f"{title}. {abstract}".strip()
    lower = source.lower()
    positions = []
    for token in tokenizer(query):
        p = lower.find(token)
        if p >= 0:
            positions.append(p)
    p = min(positions) if positions else 0
    start = max(0, p - pre)
    return source[start:start + length], start
