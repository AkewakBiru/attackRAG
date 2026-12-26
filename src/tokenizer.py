"""Cybersecurity-aware tokenizer for BM25 lexical search.

Standard whitespace/alphanumeric tokenizers split identifiers like
`CVE-2026-109618`, `CWE-918`, `T1059.001`, and defanged domains like
`sfrclak[.]com` into noisy fragments. Preserving them as atomic tokens
improves exact-match recall on CTI queries.
"""

from __future__ import annotations

import re

# Ordered from most specific cybersecurity identifier to general words.
_CTI_TOKEN_PATTERN = re.compile(
    r"""
    \bcve-\d{4}-\d{4,7}\b                              # CVE IDs (e.g., CVE-2026-109618)
    | \bcwe-\d{1,5}\b                                  # CWE IDs (e.g., CWE-918)
    | \bghsa-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}\b     # GitHub Security Advisories
    | \bt1\d{3}(?:\.\d{3})?\b                          # MITRE ATT&CK techniques (T1660, T1059.001)
    | \b(?:unc|apt|ta|fin)\d{1,5}\b                    # Threat actor tracking IDs (UNC6780, APT28)
    | \b(?:[a-z0-9-]+\[\.\])+[a-z]{2,10}\b             # Defanged domains (sfrclak[.]com)
    | \b(?:\d{1,3}\[\.\]){3}\d{1,3}\b                  # Defanged IPv4 (83[.]142[.]209[.]203)
    | \b(?:\d{1,3}\.){3}\d{1,3}\b                      # Standard IPv4
    | \b[a-z0-9]+(?:[._/-][a-z0-9]+)+\b                # Dotted/hyphenated tokens (v3.2.1, supply-chain)
    | \b[a-z0-9]+\b                                    # Plain alphanumeric words
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Minimal English stopwords that add noise to BM25 without stripping security terms.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def tokenize_cti(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize threat intelligence text while keeping CTI identifiers intact.

    Also emits normalized (refanged) forms for defanged domains/IPs so a user
    searching either `sfrclak.com` or `sfrclak[.]com` matches the same chunk.
    """
    lowered = text.lower()
    raw_tokens = _CTI_TOKEN_PATTERN.findall(lowered)

    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "[.]" in tok:
            tokens.append(tok.replace("[.]", "."))
        # For hyphenated non-CVE/CWE compounds (e.g., supply-chain), also index parts
        # so queries using spaces ("supply chain") still match.
        elif (
            "-" in tok
            and not tok.startswith(("cve-", "cwe-", "ghsa-"))
            and "." not in tok
        ):
            for part in tok.split("-"):
                if part and (not remove_stopwords or part not in _STOPWORDS):
                    tokens.append(part)
    return tokens
