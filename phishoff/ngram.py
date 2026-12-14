"""Character n-gram + Logistic Regression domain classifier (lightweight, explainable).

Domains are split into overlapping character chunks (2-5 letters, word-boundary padded), hashed into a fixed
2^18-dimension space (no vocabulary to store), TF-IDF weighted and scored by a linear model. The learned weight of
each chunk doubles as an explanation: chunks such as 'xq' or 'login' push the score up, 'ing' or 'news' push it down.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.utils import murmurhash3_32
from .utils import normalize, split_domain


def tagged(domain: str) -> str:
    """'a.b.example.co.uk' -> 'a.b example .co.uk TLD_co_uk NSUB2': the parts are separate words, so character chunks
    never cross the subdomain/name/suffix boundary, plus whole-word tags for the suffix and subdomain depth."""
    sub, label, suffix = split_domain(domain)
    nsub = min(sub.count(".") + 1, 3) if sub else 0
    return (f"{sub} " if sub else "") + f"{label} .{suffix} TLD_{suffix.replace('.', '_')} NSUB{nsub}"


class CharNgramModel:
    def __init__(self, ngram_range=(2, 5), C: float = 16.0, n_features: int = 2 ** 18, tags: bool = False):
        self.tags = tags             # tagged(): domain parts as words + suffix/depth tags (adds a word-level vector)
        self.hv = HashingVectorizer(analyzer="char_wb", ngram_range=tuple(ngram_range), n_features=n_features,
                                    alternate_sign=False, norm=None, lowercase=True)
        self.hw = HashingVectorizer(analyzer="word", token_pattern=r"\S+", n_features=2 ** 16, alternate_sign=False,
                                    norm=None, lowercase=False) if tags else None
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        self.lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", solver="liblinear")

    def _matrix(self, domains, fit: bool = False):
        if getattr(self, "tags", False):
            texts = [tagged(normalize(d)) for d in domains]
            counts = hstack([self.hv.transform(texts), self.hw.transform(texts)]).tocsr()
        else:
            counts = self.hv.transform([normalize(d) for d in domains])
        return self.tfidf.fit_transform(counts) if fit else self.tfidf.transform(counts)

    def fit(self, domains, y):
        self.lr.fit(self._matrix(domains, fit=True), y)
        return self

    def predict_proba(self, domains) -> np.ndarray:
        return self.lr.predict_proba(self._matrix(domains))[:, 1]

    def _index(self, gram: str) -> int:
        h = murmurhash3_32(gram, seed=0)          # same hashing as HashingVectorizer
        return abs(h) % self.hv.n_features if h != -2 ** 31 else (2 ** 31 - 1) % self.hv.n_features

    def top_ngrams(self, domain: str, k: int = 3):
        """Character chunks of `domain` with the largest learned weights: [(chunk, weight), ...], strongest first."""
        coef, idf = self.lr.coef_[0], self.tfidf.idf_
        seen = {}
        for g in self.hv.build_analyzer()(normalize(domain)):
            g_clean = g.strip()
            if len(g_clean) < 2 or g_clean in seen:
                continue
            i = self._index(g)
            seen[g_clean] = float(coef[i] * idf[i])
        return sorted(seen.items(), key=lambda t: -abs(t[1]))[:k]
