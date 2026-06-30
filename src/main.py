"""Entry point: classify every listing and write the results.

Pipeline:  load (schema.py) -> classify each (classify.py) -> write results.json

Run from the project root:
    python src/main.py
    python src/main.py --input data/listings.csv --output output/results.json
    python src/main.py --model claude-haiku-4-5-20251001
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from dotenv import load_dotenv
from anthropic import Anthropic

import schema
from classify import DEFAULT_MODEL, classify_listing

DEFAULT_INPUT = "data/listings.csv"
DEFAULT_OUTPUT = "output/results.json"


def run(input_path: str, output_path: str, model: str) -> list[dict]:
    """Load, classify every listing, and write the combined results to disk."""
    load_dotenv()                       # ANTHROPIC_API_KEY from .env
    client = Anthropic()

    listings = schema.load_listings(input_path)
    print(f"Loaded {len(listings)} listings. Classifying with {model}...\n")

    results: list[dict] = []
    for i, listing in enumerate(listings, start=1):
        result = classify_listing(client, listing, model=model)
        # original canonical fields + the three classification fields
        record = {**dataclasses.asdict(listing), **result}
        results.append(record)
        print(f"[{i:>2}/{len(listings)}] {listing.listing_id:<18} "
              f"-> {result['category']} ({result['confidence']})")

    _write_json(results, output_path)
    _print_summary(results, output_path)
    return results


def _write_json(results: list[dict], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)   # create output/ if missing
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def _print_summary(results: list[dict], output_path: str) -> None:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"\nWrote {len(results)} results to {output_path}")
    print("Category breakdown:")
    for category in ("Nursery", "SEN School", "Food Store", "None"):
        if category in counts:
            print(f"  {category:<12} {counts[category]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify property listings by sector.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to the input CSV.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path for results JSON.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Anthropic model to use.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output, args.model)