"""Random Forest malicious-domain classifier with per-prediction explanations."""
from __future__ import annotations
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from .features import FEATURE_NAMES, vectorize, DNSMetadata

# Human-readable phrasing: feature -> (text when it pushes toward MALICIOUS, text toward BENIGN)
REASON_TEXT = {
    "length": ("Unusually long domain name", "Normal domain length"),
    "num_labels": ("Many labels in the name", "Simple domain structure"),
    "sub_depth": ("Deeply nested subdomains", "Shallow subdomain structure"),
    "label_length": ("Long registrable label", "Short, readable registrable label"),
    "digit_ratio": ("High proportion of digits", "Few digits in the name"),
    "hyphen_count": ("Hyphen-heavy name", "No suspicious hyphenation"),
    "entropy": ("High character entropy (random-looking)", "Low character entropy (natural-looking)"),
    "label_entropy": ("Random-looking registrable label", "Natural-looking registrable label"),
    "vowel_ratio": ("Unnatural vowel/consonant balance", "Natural vowel/consonant balance"),
    "max_consonant_run": ("Long consonant runs (pronounceability)", "Pronounceable letter patterns"),
    "max_digit_run": ("Long digit sequence", "No long digit sequences"),
    "has_digit_letter_mix": ("Mixed digits and letters", "No digit/letter mixing"),
    "suspicious_tld": ("High-abuse TLD", "Reputable TLD"),
    "keyword_hits": ("Phishing keywords present (login/verify/secure...)", "No phishing keywords"),
    "is_punycode": ("Punycode/IDN label", "No punycode"),
    "has_ip_like": ("IP-address-like label", "No IP-like label"),
    "underscore_count": ("Underscores in name", "No underscores"),
    "word_coverage": ("Label is not made of recognisable words", "Label is made of recognisable words"),
    "bigram_naturalness": ("Unnatural letter combinations (random-looking)", "Natural, word-like letter combinations"),
    "rare_bigram_ratio": ("Many rare letter pairs", "Few rare letter pairs"),
    "meta_available": ("Registration metadata unavailable", "Registration metadata available"),
    "age_days_log": ("Very recently registered domain", "Long-established domain"),
    "reg_length_days": ("Short registration period", "Long registration period"),
    "days_to_expiry": ("Expires soon", "Registration well into the future"),
    "privacy_protected": ("WHOIS privacy/proxy in use", "Registrant not hidden by privacy service"),
    "nameserver_count": ("Few nameservers", "Healthy nameserver redundancy"),
    "a_record_count": ("Single/few A records", "Multiple A records"),
    "min_ttl_log": ("Very low DNS TTL (fast-flux style)", "Stable DNS TTL"),
    "mx_present": ("No mail (MX) records", "Mail (MX) records present"),
}


class DomainClassifier:
    def __init__(self, n_estimators: int = 150, max_depth: int | None = 14, seed: int = 42):
        self.rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                         min_samples_leaf=2, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=seed)
        self.feature_names = list(FEATURE_NAMES)
        self.metrics: dict = {}
        self.ngram = None            # optional CharNgramModel blended with the forest
        self.ngram_weight = 0.0      # share of the n-gram score in the blend
        self.threshold = 0.5         # decision threshold chosen on validation data
        self.stacker = None          # optional gradient-boosted model over [features, n-gram score]; replaces the blend

    # ---- training / evaluation -------------------------------------------------
    def fit(self, rows, test_size: float = 0.25, seed: int = 42, extra_train=None) -> dict:
        """`extra_train` rows are added to the training set only, so test metrics stay on `rows` alone."""
        X = np.array([vectorize(d, m, self.feature_names) for d, _, _, m in rows])
        y = np.array([lab for _, lab, _, _ in rows])
        Xtr, Xte, ytr, yte, rtr, rte = train_test_split(X, y, rows, test_size=test_size,
                                                        stratify=y, random_state=seed)
        if extra_train:
            Xtr = np.vstack([Xtr, [vectorize(d, m, self.feature_names) for d, _, _, m in extra_train]])
            ytr = np.concatenate([ytr, [lab for _, lab, _, _ in extra_train]])
        self.rf.fit(Xtr, ytr)
        proba = self.rf.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        t0 = time.perf_counter()
        for x in Xte[:500]:
            self.rf.predict_proba(x.reshape(1, -1))
        lat_ms = (time.perf_counter() - t0) / min(500, len(Xte)) * 1000
        per_cat = {}
        for cat in sorted({r[2] for r in rte}):
            idx = [i for i, r in enumerate(rte) if r[2] == cat]
            per_cat[cat] = round(float(accuracy_score(yte[idx], pred[idx])), 4)
        self.metrics = {
            "n_train": int(len(ytr)), "n_test": int(len(yte)),
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "precision": round(float(precision_score(yte, pred)), 4),
            "recall": round(float(recall_score(yte, pred)), 4),
            "f1": round(float(f1_score(yte, pred)), 4),
            "roc_auc": round(float(roc_auc_score(yte, proba)), 4),
            "false_positive_rate": round(float(fp / (fp + tn)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "per_category_accuracy": per_cat,
            "single_query_latency_ms": round(lat_ms, 3),
            "top_features": sorted(zip(self.feature_names, map(float, self.rf.feature_importances_)),
                                   key=lambda t: -t[1])[:10],
        }
        return self.metrics

    # ---- inference -------------------------------------------------------------
    def predict_proba(self, domain: str, meta: DNSMetadata | None = None) -> float:
        x = np.array(vectorize(domain, meta, self.feature_names)).reshape(1, -1)
        if self.stacker is not None:
            p_ng = float(self.ngram.predict_proba([domain])[0])
            return float(self.stacker.predict_proba(np.hstack([x, [[p_ng]]]))[0, 1])
        p = float(self.rf.predict_proba(x)[0, 1])
        if self.ngram is not None:
            p = self.ngram_weight * float(self.ngram.predict_proba([domain])[0]) + (1 - self.ngram_weight) * p
        return p

    def explain(self, domain: str, meta: DNSMetadata | None = None, top_k: int = 4):
        """Per-feature contributions to P(malicious) via decision-path attribution
        (Saabas / 'treeinterpreter' method, implemented directly on sklearn trees).
        Returns (probability, bias, [(feature, contribution, reason_text), ...])."""
        x = np.array(vectorize(domain, meta, self.feature_names)).reshape(1, -1).astype(np.float32)
        contrib = np.zeros(len(self.feature_names))
        bias = 0.0
        for est in self.rf.estimators_:
            t = est.tree_
            vals = t.value[:, 0, :]
            probs = vals / vals.sum(axis=1, keepdims=True)
            p1 = probs[:, 1] if probs.shape[1] > 1 else np.zeros(len(probs))
            path = est.decision_path(x).indices
            bias += p1[path[0]]
            for a, b in zip(path[:-1], path[1:]):
                contrib[t.feature[a]] += p1[b] - p1[a]
        n = len(self.rf.estimators_)
        w = self.ngram_weight if self.ngram is not None else 0.0
        contrib, bias = contrib / n * (1 - w), bias / n * (1 - w)
        out, c_ng = [], 0.0
        if self.ngram is not None:           # n-gram share, explained by its strongest letter chunks
            p_ng = float(self.ngram.predict_proba([domain])[0])
            c_ng = w * (p_ng - 0.5)
            grams = [g for g, v in self.ngram.top_ngrams(domain, 6) if (v > 0) == (c_ng > 0)][:3]
            if abs(c_ng) >= 0.01 and grams:
                q = ", ".join(f"'{g}'" for g in grams)
                txt = (f"Letter patterns typical of malicious names ({q})" if c_ng > 0
                       else f"Letter patterns typical of legitimate names ({q})")
                out.append(("char_ngram", c_ng, txt))
            bias += w * 0.5
        for i in np.argsort(-np.abs(contrib))[:top_k]:
            if abs(contrib[i]) < 0.01:
                continue
            name = self.feature_names[i]
            txt = REASON_TEXT[name][0 if contrib[i] > 0 else 1]
            out.append((name, float(contrib[i]), txt))
        total = bias + contrib.sum() + c_ng
        if self.stacker is not None and abs(total - bias) > 1e-9:
            # the stacker scores the domain; RF + n-gram attributions are rescaled so they sum to its probability
            k = (self.predict_proba(domain, meta) - bias) / (total - bias)
            out = [(n, c * k, t) for n, c, t in out]
            total = bias + (total - bias) * k
        out.sort(key=lambda t: -abs(t[1]))
        return total, bias, out[:top_k]

    # ---- persistence -----------------------------------------------------------
    def save(self, path: str):
        joblib.dump({"rf": self.rf, "metrics": self.metrics, "features": self.feature_names, "ngram": self.ngram,
                     "ngram_weight": self.ngram_weight, "threshold": self.threshold, "stacker": self.stacker},
                    path, compress=3)

    @classmethod
    def load(cls, path: str) -> "DomainClassifier":
        blob = joblib.load(path)
        obj = cls()
        obj.rf, obj.metrics, obj.feature_names = blob["rf"], blob["metrics"], blob["features"]
        obj.ngram, obj.ngram_weight = blob.get("ngram"), blob.get("ngram_weight", 0.0)   # older models: forest only
        obj.threshold = blob.get("threshold", 0.5)
        obj.stacker = blob.get("stacker")       # older models: weighted blend
        obj.rf.n_jobs = 1  # single-query inference is faster without thread-pool overhead
        return obj
