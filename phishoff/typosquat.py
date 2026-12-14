"""Phishing / typosquatting detection with lightweight string similarity (no heavy ML).

Three complementary techniques:
  * Levenshtein edit distance       - catches near-miss spellings (gooogle, paypai)
  * Homoglyph / leet normalisation  - catches look-alike characters (p4ypal, rn -> m)
  * Variant generation              - pre-computes the typo permutations attackers register for each
                                      protected brand (omission, repetition, transposition, adjacent-key
                                      replacement/insertion, homoglyph swap, hyphenation, vowel swap) so a
                                      lookup is a single O(1) dictionary hit at query time
Plus combosquatting (brand + extra words) and brand-in-subdomain checks.
"""
from __future__ import annotations
from dataclasses import dataclass
from .utils import split_domain, normalize
from .wordlist import WORDS as _WORDS

# Compact brand list (extendable via data/brands.txt).
DEFAULT_BRANDS = [
    "google", "facebook", "paypal", "amazon", "apple", "microsoft", "netflix", "instagram",
    "whatsapp", "linkedin", "twitter", "github", "dropbox", "adobe", "ebay", "yahoo",
    "outlook", "office365", "icloud", "spotify", "paytm", "phonepe", "flipkart", "hdfcbank",
    "icicibank", "sbi", "axisbank", "binance", "coinbase", "metamask", "dhl", "fedex",
]
LEGIT_SUFFIXES = {"com", "in", "org", "net", "co.uk", "co.in", "io"}
HIGH_ABUSE_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click"}
HOMOGLYPHS = {"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
              "@": "a", "$": "s", "vv": "w", "rn": "m"}
KEYBOARD_ADJ = {  # QWERTY neighbours for adjacent-key typos
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij",
    "i": "uok", "o": "ipl", "p": "ol", "a": "qsz", "s": "awdx", "d": "serfc", "f": "drtgv",
    "g": "ftyhb", "h": "gyujn", "j": "huikm", "k": "jiol", "l": "kop", "z": "asx",
    "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def demunge(s: str) -> str:
    for k in sorted(HOMOGLYPHS, key=len, reverse=True):
        s = s.replace(k, HOMOGLYPHS[k])
    return s


# Reverse homoglyph map used when *generating* variants (letter -> look-alike substitutes).
GLYPH_SWAPS = {"o": "0", "l": "1", "i": "1l", "e": "3", "a": "4@", "s": "5$", "t": "7", "b": "8", "g": "9q",
               "m": ["rn"], "w": ["vv"]}
VOWELS_SET = "aeiou"


def generate_variants(brand: str) -> dict[str, str]:
    """Return {variant_label: technique} for the typo permutations of `brand`.

    Mirrors the permutation families used by dnstwist-style tools, but kept small and dependency-free.
    The brand itself is never included.
    """
    b = brand.lower()
    out: dict[str, str] = {}

    def add(v: str, tech: str):
        if v and v != b and v not in out and all(c.isalnum() or c in "-@$" for c in v):
            out[v] = tech

    n = len(b)
    for i in range(n):
        add(b[:i] + b[i + 1:], "omission")                                  # gogle
        add(b[:i] + b[i] + b[i:], "repetition")                             # gooogle
        if i < n - 1 and b[i] != b[i + 1]:
            add(b[:i] + b[i + 1] + b[i] + b[i + 2:], "transposition")       # googel
        for k in KEYBOARD_ADJ.get(b[i], ""):
            add(b[:i] + k + b[i + 1:], "adjacent-key replacement")          # foogle
            add(b[:i] + k + b[i:], "adjacent-key insertion")                # gfoogle
        swaps = GLYPH_SWAPS.get(b[i], "")
        for g in (swaps if isinstance(swaps, list) else list(swaps)):
            add(b[:i] + g + b[i + 1:], "homoglyph")                         # g00gle (first pass)
        if b[i] in VOWELS_SET:
            for v in VOWELS_SET:
                if v != b[i]:
                    add(b[:i] + v + b[i + 1:], "vowel swap")                # guogle
        if 0 < i < n:
            add(b[:i] + "-" + b[i:], "hyphenation")                         # goo-gle
    # all-occurrence homoglyph swaps (g00gle, faceb00k)
    for ch, swaps in GLYPH_SWAPS.items():
        if ch in b:
            for g in (swaps if isinstance(swaps, list) else list(swaps)):
                add(b.replace(ch, g), "homoglyph")
    return out


@dataclass
class TypoResult:
    score: float            # 0..1
    brand: str | None
    techniques: list[str]
    reasons: list[str]


class TypoSquatDetector:
    def __init__(self, brands: list[str] | None = None):
        self.brands = [b.lower() for b in (brands or DEFAULT_BRANDS)]
        # Pre-generated variant index: label -> (brand, technique). Built once, O(1) at query time.
        self.variant_index: dict[str, tuple[str, str]] = {}
        for brand in self.brands:
            if len(brand) < 4:          # very short brands (dhl, sbi) produce too many collisions
                continue
            for v, tech in generate_variants(brand).items():
                # skip variants that are themselves ordinary words or too short to be distinctive (bay, cloud)
                if len(v.replace("-", "")) < 5 or v in _WORDS:
                    continue
                self.variant_index.setdefault(v, (brand, tech))

    @classmethod
    def from_file(cls, path: str) -> "TypoSquatDetector":
        with open(path) as f:
            return cls([l.strip() for l in f if l.strip() and not l.startswith("#")])

    def analyze(self, domain: str) -> TypoResult:
        d = normalize(domain)
        sub, label, suffix = split_domain(d)
        techs: list[str] = []
        reasons: list[str] = []
        score = 0.0
        if "xn--" in label:
            techs.append("punycode/IDN homograph")
            reasons.append("Domain uses punycode (possible IDN homograph attack)")
            score = 0.45

        # Exact brand label on a normal suffix, with no subdomain trickery => legitimate-looking.
        for brand in self.brands:
            if label == brand and suffix in LEGIT_SUFFIXES and not self._brand_in(sub, brand):
                return TypoResult(0.0, None, [], [])

        hit = self.variant_index.get(label)
        combo_variant = False
        if hit is None and "-" in label:
            # look-alike brand combined with extra words: faceboook-login, paypa1-secure
            for tok in label.split("-"):
                if tok in self.variant_index:
                    hit, combo_variant = self.variant_index[tok], True
                    break
        best_brand, best, b_techs, b_reasons = None, 0.0, [], []
        for brand in self.brands:
            s, t, r = self._match(label, sub, suffix, brand)
            if s > best:
                best, best_brand, b_techs, b_reasons = s, brand, t, r
        if hit and (best_brand is None or best_brand == hit[0]):
            brand, tech = hit
            vscore = 0.9 if tech == "homoglyph" else 0.85
            tld_note = None
            if best_brand is None:
                best_brand, b_techs, b_reasons = brand, [], []
                if suffix.split(".")[-1] in HIGH_ABUSE_TLDS:
                    vscore = min(1.0, vscore + 0.1)
                    tld_note = f"Brand look-alike on high-abuse TLD .{suffix}"
            b_techs.append(f"generated variant ({tech})")
            if combo_variant:
                b_techs.append("brand + extra token")
                b_reasons.append(f"'{label}' combines a {tech} variant of '{brand}' with extra words")
                vscore = min(1.0, vscore + 0.05)
            else:
                b_reasons.append(f"'{label}' matches a generated {tech} variant of '{brand}'")
            if tld_note:
                b_reasons.append(tld_note)
            best = max(best, vscore)
        if best_brand:
            techs += b_techs
            reasons += b_reasons
            score = max(score, best)
        return TypoResult(round(min(score, 1.0), 3), best_brand, techs, reasons)

    @staticmethod
    def _brand_in(sub: str, brand: str) -> bool:
        return bool(sub) and brand in sub

    def _match(self, label: str, sub: str, suffix: str, brand: str):
        techs, reasons, score = [], [], 0.0
        dm = demunge(label)
        if label != brand and dm == brand:
            techs.append("homoglyph/leet substitution")
            reasons.append(f"'{label}' mimics '{brand}' via look-alike characters")
            score = 0.9
        elif label != brand and len(brand) >= 5:
            dist = levenshtein(label, brand)
            if dist == 1:
                techs.append("single-edit typo")
                reasons.append(f"'{label}' is 1 edit away from '{brand}'")
                score = 0.85
                if self._is_adjacent_key_typo(label, brand):
                    techs.append("adjacent-key typo")
            elif dist == 2 and len(brand) >= 7:
                techs.append("two-edit typo")
                reasons.append(f"'{label}' is 2 edits from '{brand}'")
                score = 0.6
        if label != brand and len(brand) >= 4 and (brand in label or brand in dm):
            techs.append("brand + extra token")
            reasons.append(f"Registrable name embeds brand '{brand}' with extra words (combosquatting)")
            score = max(score, 0.75)
        if self._brand_in(sub, brand) and label != brand:
            techs.append("brand in subdomain")
            reasons.append(f"Brand '{brand}' appears in subdomain of unrelated domain '{label}.{suffix}'")
            score = max(score, 0.8)
        if score and suffix.split(".")[-1] in HIGH_ABUSE_TLDS:
            score = min(1.0, score + 0.1)
            reasons.append(f"Brand look-alike on high-abuse TLD .{suffix}")
        return score, techs, reasons

    @staticmethod
    def _is_adjacent_key_typo(a: str, b: str) -> bool:
        if len(a) != len(b):
            return False
        diffs = [(x, y) for x, y in zip(a, b) if x != y]
        return len(diffs) == 1 and diffs[0][0] in KEYBOARD_ADJ.get(diffs[0][1], "")
