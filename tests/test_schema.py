"""Tests for schema.load_listings against the sample data/listings.csv."""
from pathlib import Path

import schema

DATA_PATH = str(Path(__file__).parent.parent / "data" / "listings.csv")

VALID_TENURES = {"freehold", "leasehold", "long_leasehold", "unknown"}


def test_all_rows_load():
    """Guards that every row in the sample CSV is parsed into a Listing."""
    listings = schema.load_listings(DATA_PATH)
    assert len(listings) == 23


def test_no_float_artifacts_in_ids():
    """Guards against numeric IDs being stringified as floats (e.g. '123.0')."""
    listings = schema.load_listings(DATA_PATH)
    assert all(not listing.listing_id.endswith(".0") for listing in listings)


def test_every_listing_has_evidence():
    """Guards that the classifier always has non-empty text to read per row."""
    listings = schema.load_listings(DATA_PATH)
    assert all(listing.evidence().strip() for listing in listings)


def test_key_features_all_parse():
    """Guards that no row fell back to stashing raw keyFeatures in `other`."""
    listings = schema.load_listings(DATA_PATH)
    assert all("keyFeatures_raw" not in listing.other for listing in listings)


def test_tenure_is_always_clean():
    """Regression: tenure must be a clean label, never a leaked stringified dict."""
    listings = schema.load_listings(DATA_PATH)
    assert all(listing.tenure in VALID_TENURES for listing in listings)
