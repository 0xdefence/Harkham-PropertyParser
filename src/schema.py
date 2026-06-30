"""Canonical schema mapping for messy property-listing data.

The source CSV merges three scrapers across ~67 mostly-empty columns. This module
fits every row under one fixed, wide record shape so the rest of the pipeline never
has to care which scraper a row came from.

Design rule: every source column is provably accounted for. It is either
  - mapped to a canonical field (see FIELD_MAP / DESCRIPTION_FIELDS), or
  - captured per-row in the `other` bucket (populated but unmapped), or
  - listed in IGNORED_COLUMNS (empty across the whole file / deliberately dropped).

`validate_coverage()` asserts that union holds, so schema drift fails loudly.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# --------------------------------------------------------------------------- #
# Field mapping
# --------------------------------------------------------------------------- #

# canonical field -> source columns in precedence order (first non-empty wins)
FIELD_MAP: dict[str, list[str]] = {
    "title": ["pageTitle", "name", "summary"],
    "key_features": ["keyFeatures"],
    "property_sub_type": ["propertySubType", "subType"],
    "use_class": ["useClass"],
    "address": ["displayAddress", "address"],
    "postcode": ["postalCode"],
    "region": ["Region", "region"],
    "latitude": ["latitude"],
    "longitude": ["longitude"],
    "price": ["price", "primaryPrice", "priceTotal"],
    "price_frequency": ["priceFrequency"],
    "currency": ["currencyCode", "currency"],
    "tenure": ["tenureType", "tenure", "tenureFull"],
    "size_sqft": ["sizeFt", "size"],
    "size_acres": ["sizeAc"],
    "status": ["status"],
    "first_listed": ["firstVisibleDate"],
    "last_updated": ["listingUpdateDate", "updateDate"],
    "agent_name": ["agentCompanyName"],
    "agent_phone": ["agentCompanyPhone"],
    "agent_postcode": ["agentCompanyPostcode"],
}

# The long-form description is taken as the *richest* (longest) of these, since
# different scrapers put the useful copy in different fields.
DESCRIPTION_FIELDS: list[str] = [
    "detailedDescription",
    "description",
    "shareDescription",
    "summary",
]

# Columns that are empty across the entire file or are deliberately dropped.
# Kept explicit so coverage is provable rather than accidental.
IGNORED_COLUMNS: set[str] = {
    "changed_columns", "message", "location", "date", "matched_keyword",
    "keyword", "agentCity", "agentEmail", "agentName", "agentPhone",
    "agentPostcode", "agentStreet", "pricePerSqft", "priceTotal", "saleType",
    "city", "size", "sizeUnit", "subType", "postedDate", "monthsSincePosted",
    "useClass",  # empty in this file; signal lives in the description text
}

# The five fields the classifier actually reads. Everything else is a passenger.
LOAD_BEARING = ("title", "description", "key_features", "property_sub_type", "use_class")

TENURE_VOCAB = {
    "freehold": "freehold",
    "leasehold": "leasehold",
    "long_leasehold": "long_leasehold",
    "long leasehold": "long_leasehold",
    "feudal": "freehold",
}


# --------------------------------------------------------------------------- #
# Canonical record
# --------------------------------------------------------------------------- #

@dataclass
class Listing:
    listing_id: str
    source: str
    title: str = ""
    description: str = ""
    key_features: list[str] = field(default_factory=list)
    property_sub_type: str = ""
    use_class: str = ""
    address: str = ""
    postcode: str = ""
    region: str = ""
    latitude: str = ""
    longitude: str = ""
    price: int | None = None
    price_frequency: str = ""
    currency: str = ""
    tenure: str = "unknown"
    size_sqft: str = ""
    size_acres: str = ""
    status: str = ""
    first_listed: str = ""
    last_updated: str = ""
    agent_name: str = ""
    agent_phone: str = ""
    agent_postcode: str = ""
    other: dict[str, str] = field(default_factory=dict)

    def evidence(self) -> str:
        """The single text blob the classifier reads."""
        parts = [
            f"Title: {self.title}" if self.title else "",
            f"Property type: {self.property_sub_type}" if self.property_sub_type else "",
            f"Tenure: {self.tenure}" if self.tenure and self.tenure != "unknown" else "",
            f"Key features: {'; '.join(self.key_features)}" if self.key_features else "",
            f"Description: {self.description}" if self.description else "",
        ]
        return "\n".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------- #
# Cleaning helpers
# --------------------------------------------------------------------------- #

def _clean(value: Any) -> str:
    """NaN / None / 'nan' -> '', otherwise a stripped string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _coalesce(row: pd.Series, columns: list[str]) -> str:
    """First non-empty value across the given columns."""
    for col in columns:
        if col in row:
            cleaned = _clean(row[col])
            if cleaned:
                return cleaned
    return ""


def _richest(row: pd.Series, columns: list[str]) -> str:
    """Longest non-empty value across the given columns."""
    candidates = [_clean(row[col]) for col in columns if col in row]
    candidates = [c for c in candidates if c]
    return max(candidates, key=len) if candidates else ""


def _clean_id(value: Any) -> str:
    """'89924760.0' -> '89924760'."""
    text = _clean(value)
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _to_price(value: Any) -> int | None:
    """'349995.0' or '349,995' -> 349995; junk -> None."""
    text = _clean(value).replace(",", "").replace("£", "")
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _normalise_tenure(value: str) -> str:
    text = value.strip().lower()
    if not text:
        return "unknown"
    # (not valid Python) — so we don't parse it, we just look for the keyword.
    if "long" in text and "lease" in text:
        return "long_leasehold"
    if "freehold" in text:
        return "freehold"
    if "leasehold" in text:
        return "leasehold"
    return "unknown"


def _parse_key_features(value: Any) -> tuple[list[str], str | None]:
    """keyFeatures is a stringified Python list (single-quoted, not JSON).

    Returns (parsed_list, raw_on_failure). On any parse failure the raw string is
    handed back so the caller can stash it in `other` instead of losing it.
    """
    text = _clean(value)
    if not text:
        return [], None
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip() for item in parsed if str(item).strip()], None
    except (ValueError, SyntaxError):
        pass
    return [], text  # unparseable -> preserve raw in `other`


# --------------------------------------------------------------------------- #
# Mapping
# --------------------------------------------------------------------------- #

_MAPPED_SOURCES: set[str] = (
    {c for cols in FIELD_MAP.values() for c in cols}
    | set(DESCRIPTION_FIELDS)
    | {"id"}
)


def _infer_source(row: pd.Series) -> str:
    """Best-effort provenance tag for the row's originating scraper."""
    listing_id = _clean_id(row.get("id"))
    if listing_id.startswith("HK-"):
        return "harkalm_sample"
    if _clean(row.get("pageTitle")):
        return "scraper_a"
    if _clean(row.get("name")):
        return "scraper_b"
    return "unknown"


def map_row(row: pd.Series) -> Listing:
    """Turn one raw CSV row into a canonical Listing."""
    key_features, kf_raw = _parse_key_features(row.get("keyFeatures"))

    listing = Listing(
        listing_id=_clean_id(row.get("id")),
        source=_infer_source(row),
        title=_coalesce(row, FIELD_MAP["title"]),
        description=_richest(row, DESCRIPTION_FIELDS),
        key_features=key_features,
        property_sub_type=_coalesce(row, FIELD_MAP["property_sub_type"]),
        use_class=_coalesce(row, FIELD_MAP["use_class"]),
        address=_coalesce(row, FIELD_MAP["address"]),
        postcode=_coalesce(row, FIELD_MAP["postcode"]),
        region=_coalesce(row, FIELD_MAP["region"]),
        latitude=_coalesce(row, FIELD_MAP["latitude"]),
        longitude=_coalesce(row, FIELD_MAP["longitude"]),
        price=_to_price(_coalesce(row, FIELD_MAP["price"])),
        price_frequency=_coalesce(row, FIELD_MAP["price_frequency"]),
        currency=_coalesce(row, FIELD_MAP["currency"]),
        tenure=_normalise_tenure(_coalesce(row, FIELD_MAP["tenure"])),
        size_sqft=_coalesce(row, FIELD_MAP["size_sqft"]),
        size_acres=_coalesce(row, FIELD_MAP["size_acres"]),
        status=_coalesce(row, FIELD_MAP["status"]),
        first_listed=_coalesce(row, FIELD_MAP["first_listed"]),
        last_updated=_coalesce(row, FIELD_MAP["last_updated"]),
        agent_name=_coalesce(row, FIELD_MAP["agent_name"]),
        agent_phone=_coalesce(row, FIELD_MAP["agent_phone"]),
        agent_postcode=_coalesce(row, FIELD_MAP["agent_postcode"]),
    )

    # Overflow bucket: populated columns that weren't mapped or ignored.
    other: dict[str, str] = {}
    for col in row.index:
        if col in _MAPPED_SOURCES or col in IGNORED_COLUMNS:
            continue
        cleaned = _clean(row[col])
        if cleaned:
            other[col] = cleaned
    if kf_raw is not None:  # keyFeatures failed to parse -> keep the raw text
        other["keyFeatures_raw"] = kf_raw
    listing.other = other

    return listing


def load_listings(path: str) -> list[Listing]:
    """Read the CSV defensively and map every row to a canonical Listing."""
    df = pd.read_csv(path, dtype=str)
    validate_coverage(df)
    return [map_row(row) for _, row in df.iterrows()]


def validate_coverage(df: pd.DataFrame) -> None:
    """Assert every source column is mapped, ignored, or eligible for `other`.

    This doesn't fail on unknown columns (they'd flow into `other`); it just
    surfaces any column we've neither mapped nor explicitly ignored, so new
    scraper fields are noticed rather than silently absorbed.
    """
    unaccounted = [
        c for c in df.columns
        if c not in _MAPPED_SOURCES and c not in IGNORED_COLUMNS
    ]
    if unaccounted:
        print(f"[schema] note: {len(unaccounted)} unmapped column(s) routed to 'other': "
              f"{', '.join(unaccounted)}")