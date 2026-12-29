"""URL feature extraction for phishing detection (standard library only)."""
import math
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "update", "secure", "account", "bank",
    "confirm", "password", "paypal", "ebay", "free", "bonus", "wallet", "webscr",
]
SHORTENERS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly"]
RISKY_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "zip", "country"}

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "num_dots", "num_hyphens",
    "num_underscores", "num_slashes", "num_digits", "num_special_chars",
    "num_subdomains", "has_at_symbol", "has_ip_address", "uses_https",
    "has_port", "double_slash_in_path", "suspicious_word_count",
    "is_shortener", "risky_tld", "digit_ratio", "entropy", "num_params",
]


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {c: text.count(c) for c in set(text)}
    n = len(text)
    return -sum((v / n) * math.log2(v / n) for v in freq.values())


def extract_features(url: str) -> dict:
    url = str(url).strip()
    to_parse = url if "://" in url else "http://" + url
    parsed = urlparse(to_parse)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    lower = url.lower()

    labels = host.split(".") if host else []
    tld = labels[-1] if labels else ""
    num_subdomains = max(len(labels) - 2, 0)
    is_ip = bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host)) or bool(
        re.fullmatch(r"0x[0-9a-f]+", host)
    )
    digits = sum(c.isdigit() for c in url)

    return {
        "url_length": len(url),
        "hostname_length": len(host),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": digits,
        "num_special_chars": sum(not c.isalnum() for c in url),
        "num_subdomains": num_subdomains,
        "has_at_symbol": int("@" in url),
        "has_ip_address": int(is_ip),
        "uses_https": int(parsed.scheme == "https"),
        "has_port": int(parsed.port is not None) if _safe_port(parsed) else 0,
        "double_slash_in_path": int("//" in path),
        "suspicious_word_count": sum(w in lower for w in SUSPICIOUS_WORDS),
        "is_shortener": int(any(s in host for s in SHORTENERS)),
        "risky_tld": int(tld in RISKY_TLDS),
        "digit_ratio": digits / len(url) if url else 0.0,
        "entropy": _entropy(url),
        "num_params": len(parsed.query.split("&")) if parsed.query else 0,
    }


def _safe_port(parsed) -> bool:
    try:
        parsed.port
        return True
    except ValueError:
        return False


def features_as_list(url: str) -> list:
    f = extract_features(url)
    return [f[name] for name in FEATURE_NAMES]
