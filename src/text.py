"""Text preparation shared by retrieval and later model training."""
from __future__ import annotations

import html
import re
import unicodedata

TEXT_VERSION = 1
PRODUCT_FIELDS = ("title", "store", "features", "description")
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


def normalize_text(text: str) -> str:
    text = HTML_TAG_PATTERN.sub(" ", html.unescape(text))
    return unicodedata.normalize("NFKC", text).casefold()


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))


def field_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(field_text(part) for part in value)
    raise ValueError("Unsupported product metadata value type")


def product_text(product: dict, title_repeat: int = 1) -> str:
    if title_repeat < 1:
        raise ValueError("title_repeat must be positive")
    title = field_text(product.get("title"))
    return "\n".join([title] * title_repeat + [field_text(product.get(key)) for key in PRODUCT_FIELDS[1:]])


def query_text(query: dict) -> str:
    """Use text from all five reviews; omit IDs, ratings, votes and timestamps."""
    return "\n".join(review["text"] for review in query["reviews"])
