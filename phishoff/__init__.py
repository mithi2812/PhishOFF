"""PhishOff - AI-Powered Lightweight DNS Filtering System.

RPZ policy zones (first line of defence) + Random Forest classification + WHOIS/RDAP metadata +
string-similarity phishing detection (Levenshtein, homoglyphs, generated variants) + DNS tunneling
heuristics + resolver comparison, fused into a risk score with a confidence score and explainable
reasons, enforced through RPZ, with a live web dashboard.
"""
__version__ = "1.1.0"
