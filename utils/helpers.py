"""Small reusable helper functions (no classes needed here)."""
import re
from typing import List, Optional, Tuple


def format_price(value: float, symbol: str = "₹") -> str:
    """12345.0 -> '₹12,345' (Indian digit grouping is not used, plain commas)."""
    try:
        return f"{symbol}{float(value):,.0f}"
    except (TypeError, ValueError):
        return "N/A"


def parse_semicolon_list(text: Optional[str]) -> List[str]:
    """'a; b; c' -> ['a', 'b', 'c'] (empty / None safe)."""
    if not text or str(text).lower() == "nan":
        return []
    return [part.strip() for part in str(text).split(";") if part.strip()]


def parse_specs(text: Optional[str]) -> dict:
    """'RAM: 8GB; Storage: 128GB' -> {'RAM': '8GB', 'Storage': '128GB'}."""
    specs = {}
    for item in parse_semicolon_list(text):
        if ":" in item:
            key, value = item.split(":", 1)
            specs[key.strip()] = value.strip()
        else:
            specs[item] = ""
    return specs


def specs_to_text(specs: dict) -> str:
    return "; ".join(f"{k}: {v}" for k, v in specs.items())


_NUM = r"(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lakh|lakhs|lac)?"


def _to_number(num: str, unit: Optional[str]) -> float:
    value = float(num.replace(",", ""))
    unit = (unit or "").lower()
    if unit in ("k", "thousand"):
        value *= 1_000
    elif unit in ("lakh", "lakhs", "lac"):
        value *= 100_000
    return value


def extract_price_constraints(query: str) -> Tuple[Optional[float], Optional[float]]:
    """Understand budgets in natural language.

    Examples
    --------
    'phones under 20000'            -> (None, 20000)
    'laptops above 50k'             -> (50000, None)
    'between 10000 and 25000'       -> (10000, 25000)
    'budget of 30k'                 -> (None, 30000)
    """
    q = query.lower().replace("₹", " ").replace("rs.", " ").replace("rs", " ").replace("inr", " ")

    between = re.search(r"between\s+" + _NUM + r"\s+(?:and|to|-)\s+" + _NUM, q)
    if between:
        low = _to_number(between.group(1), between.group(2))
        high = _to_number(between.group(3), between.group(4))
        return (min(low, high), max(low, high))

    rng = re.search(_NUM + r"\s*(?:-|to)\s*" + _NUM, q)
    if rng and (rng.group(2) or rng.group(4) or float(rng.group(1).replace(",", "")) >= 500):
        low = _to_number(rng.group(1), rng.group(2) or rng.group(4))
        high = _to_number(rng.group(3), rng.group(4))
        return (min(low, high), max(low, high))

    upper = re.search(
        r"(?:under|below|less than|within|upto|up to|max(?:imum)?|budget(?: of| is)?|cheaper than|not more than|at most)\s*" + _NUM, q
    )
    lower = re.search(
        r"(?:above|over|more than|greater than|at least|minimum|min|costlier than|starting from|from)\s*" + _NUM, q
    )
    low = _to_number(lower.group(1), lower.group(2)) if lower else None
    high = _to_number(upper.group(1), upper.group(2)) if upper else None
    return (low, high)


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    """Split long text into overlapping chunks, preferring paragraph/sentence breaks."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > chunk_size * 0.4:
                end = start + cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Text understanding helpers shared by search, comparison and recommendations
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "we", "you", "it", "is", "are", "was", "be", "do", "does",
    "to", "of", "in", "on", "for", "with", "and", "or", "at", "by", "from", "as", "any", "some",
    "show", "find", "list", "give", "get", "tell", "want", "need", "looking", "look", "please",
    "which", "what", "whats", "that", "this", "these", "those", "can", "could", "would", "should",
    "best", "good", "great", "top", "nice", "better", "under", "below", "above", "over", "between",
    "budget", "price", "priced", "cost", "costs", "cheap", "cheapest", "lowest", "highest",
    "expensive", "most", "least", "less", "more", "than", "upto", "up", "within", "around",
    "about", "buy", "recommend", "suggest", "suggestion", "options", "option", "available",
    "have", "has", "products", "product", "item", "items", "rs", "inr", "rupees", "max", "maximum",
    "min", "minimum", "please", "latest", "new", "yes", "no", "ok", "okay", "also", "how", "much",
    "who", "whose", "there", "them", "one", "ones", "like", "just", "only", "all", "under",
    "costing", "spend", "spending", "pay", "paying", "worth", "range", "approx", "approximately",
    "roughly", "limit", "rupee", "afford", "affordable", "do", "give", "got", "its", "will", "if",
    "so", "but", "not", "than", "then", "when", "where", "your", "our", "us", "tell", "know",
}

# Generic category words -> category name (a language lexicon, not product names).
CATEGORY_SYNONYMS = {
    "phone": "Smartphones", "mobile": "Smartphones", "smartphone": "Smartphones",
    "laptop": "Laptops", "notebook": "Laptops",
    "headphone": "Headphones", "earbud": "Headphones", "earphone": "Headphones",
    "headset": "Headphones", "airpod": "Headphones",
    "smartwatch": "Smartwatches", "watch": "Smartwatches", "wearable": "Smartwatches",
    "tablet": "Tablets", "tab": "Tablets",
    "accessory": "Accessories",
}

# User needs -> terms that indicate the need in specs/features.
USE_CASE_HINTS = {
    "gaming": ["gaming", "rtx", "144hz", "165hz", "240hz", "cooling"],
    "camera": ["camera", "mp", "photography", "leica"],
    "photography": ["camera", "mp", "photography", "leica"],
    "battery": ["mah", "long battery", "battery life", "days", "hours"],
    "student": ["budget friendly", "lightweight", "16gb", "512gb"],
    "travel": ["lightweight", "compact", "anc", "long battery"],
    "music": ["driver", "audiophile", "hi-res", "bass", "spatial"],
    "fitness": ["gps", "heart rate", "sports", "spo2", "workout"],
    "running": ["gps", "heart rate", "sports", "running"],
    "swimming": ["5atm", "50 meters", "100 meters", "water resistance"],
    "programming": ["16gb", "32gb", "ssd", "i5", "i7", "ryzen 5", "ryzen 7", "m3"],
    "coding": ["16gb", "32gb", "ssd", "i5", "i7", "ryzen 5", "ryzen 7", "m3"],
    "editing": ["oled", "rtx", "32gb", "16gb", "qhd", "3k"],
    "office": ["lightweight", "fingerprint", "business", "i5", "ryzen 5"],
    "drawing": ["stylus", "pen"],
    "kids": ["kids mode", "budget friendly"],
    "waterproof": ["ip68", "ip67", "ip65", "ip55", "5atm", "waterproof", "water resistance"],
    "wireless": ["wireless", "bluetooth"],
    "noise": ["anc", "noise cancellation"],
    "anc": ["anc", "noise cancellation"],
    "fast": ["fast charging"],
    "light": ["lightweight"],
    "lightweight": ["lightweight"],
}


def normalize_token(token: str) -> str:
    """Very small stemmer: lowercases and removes a plural 's' (laptops -> laptop)."""
    t = token.lower().strip()
    if len(t) > 3 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens (keeps things like '5g', '8gb', 'wi-fi')."""
    return re.findall(r"[a-z0-9][a-z0-9\-\.\+]*", (text or "").lower())


# Two-word needs that must stay together (otherwise "wireless charging" becomes two weak words).
PHRASE_HINTS = {
    "wireless charging": ["wireless charging"],
    "noise cancellation": ["anc", "noise cancellation", "noise cancelling"],
    "noise cancelling": ["anc", "noise cancellation", "noise cancelling"],
    "fast charging": ["fast charging", "super fast charging"],
    "water resistance": USE_CASE_HINTS["waterproof"],
    "water resistant": USE_CASE_HINTS["waterproof"],
    "battery life": ["battery life", "long battery", "mah", "hours", "days"],
    "heart rate": ["heart rate"],
    "stylus support": ["stylus"],
    "bluetooth calling": ["bluetooth calling"],
}


def requirement_groups(text: str) -> List[Tuple[str, List[str]]]:
    """Turn free text like 'gaming laptop with good battery' into requirement groups.

    Each group is (label, [terms]); a product satisfies a group if ANY term appears
    in its searchable text.
    """
    groups: List[Tuple[str, List[str]]] = []
    seen = set()
    lowered = (text or "").lower()
    for phrase, terms in PHRASE_HINTS.items():
        if phrase in lowered:
            lowered = lowered.replace(phrase, " ")
            if phrase not in seen:
                seen.add(phrase)
                groups.append((phrase, list(dict.fromkeys([phrase] + terms))))
    text = lowered
    for raw in tokenize(text):
        tok = raw.strip(".-")
        norm = normalize_token(tok)
        if not tok or tok in STOPWORDS or norm in STOPWORDS or norm in CATEGORY_SYNONYMS:
            continue
        if re.fullmatch(r"\d[\d,\.]*k?", tok):  # bare numbers are price words, not features
            continue
        if norm in seen:
            continue
        seen.add(norm)
        terms = USE_CASE_HINTS.get(norm) or USE_CASE_HINTS.get(tok) or [tok]
        groups.append((norm, list(dict.fromkeys([norm] + terms))))
    return groups


_EMPTY_VALUES = {"none", "no", "n/a", "not applicable", "not specified", ""}


def spec_text(product) -> str:
    """Specs as searchable text. Entries like 'Noise Cancellation: None' are skipped so that a
    search for 'noise cancellation' does not return products that do NOT have it."""
    return " ".join(f"{k} {v}" for k, v in product.specifications.items()
                    if str(v).strip().lower() not in _EMPTY_VALUES)


def product_search_text(product) -> str:
    return " ".join([
        product.name, product.brand, product.category,
        spec_text(product), "; ".join(product.features), product.description,
    ]).lower()
