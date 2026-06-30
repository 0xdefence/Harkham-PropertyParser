"""LLM classification layer.

Receives a clean `Listing` (from schema.py), reads its `.evidence()` blob, and
returns a structured result: {category, confidence, reasoning}.

The output is forced through a tool schema with enum-constrained fields, so the
model cannot return free text or an off-list label. Invalid responses retry once,
then fall back to a safe None/Low — a single bad call never aborts the batch.
"""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from schema import Listing

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
VALID_CATEGORIES = {"Nursery", "SEN School", "Food Store", "None"}
VALID_CONFIDENCE = {"High", "Medium", "Low"}

# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """\
You classify UK commercial property listings for an acquisitions team that buys
sites for three uses: children's nurseries, SEN (special educational needs)
schools, and food stores. Assign exactly one category: "Nursery", "SEN School",
"Food Store", or "None".

DEFINITIONS
- Nursery: currently operating as, or holding specific planning consent (e.g.
  D1/F1) for, a children's day nursery. A property merely in Use Class E and
  marketed as "currently a nursery" but offered vacant with a range of E-class
  alternative uses is still Nursery, but at Medium confidence (the use is not
  locked in).
- SEN School: operating as, or consented for, a special educational needs or
  specialist education facility.
- Food Store: a food-retail unit (convenience store, supermarket) - whether
  trading, vacant, or former. ALSO the acquirer's named food-store conversion
  targets: public houses, car showrooms, MOT centres, and shopping parades.
- None: anything else - industrial, warehousing, land, offices, generic retail,
  medical/healthcare, hospitality (cafes, restaurants), residential or mixed-use
  development without one of the uses above.

RULES
1. Classify on the property's stated, current, or clearly-intended use, or its
   explicit planning consent. Do not invent a use the listing does not support.
2. Treat vague phrases like "suitable for a variety of alternative uses" as a
   reason to LOWER confidence or choose None - never as positive evidence.
3. Classify the asset being SOLD, judged by its own use, type, or planning
   consent - NOT by words that merely appear in the address, building name,
   street name, or as a nearby business or amenity. A unit on a street called
   "X Parade" is not a shopping parade; a shop near a Tesco is not itself a food
   store; a property near a school is not a school or nursery.
4. A former food-retail use (e.g. former Co-op / Costcutter) IS a Food Store.
5. The named conversion targets (a public house, car showroom, MOT centre, or
   shopping parade) count only when that is the property's ACTUAL type, not when
   the word appears incidentally. When they do apply, classify as Food Store at
   LOW confidence, since this is conversion potential, not current food use.
   Also treat as Food Store at LOW confidence any premises whose EXISTING fit-out
   in the unit being sold gives a material head-start to a food operator - e.g. a
   former cafe or restaurant with commercial kitchen facilities. This is conversion
   potential, not current food retail, so confidence is Low. A kitchen located only
   in residential accommodation above does not count.
6. A standalone service unit whose actual use is a sunbed/tanning shop,
   hairdresser, beauty salon, nail bar, or similar is None. Do NOT classify it
   as Food Store because the street or building is named "...Parade", because
   the area is described as "convenience-led", or because a food store trades
   nearby. Judge the unit's own use, not its name or neighbours.
7. Watch for negation: "no consent for childcare or education" is NOT Nursery/SEN.

CONFIDENCE - judge how strongly the evidence supports your chosen label:
- High: an explicit, current, stated use, or specific sticky planning consent
  (e.g. D1/F1 nursery or school consent, or a trading business). A clear read
  deserves High, including a clear None.
- Medium: the right category but the evidence is softer - a vacant former use,
  "suitable for a variety of uses", OR a vacant property whose use sits in the
  broad, freely-interchangeable Use Class E (where the current use is not locked
  in and the listing markets a range of E-class alternatives).
- Low: the label rests on inference rather than a stated fact - the conversion
  targets and food fit-out head-start cases.

Cite the specific signal that decided it in one sentence (max ~30 words), quoting
the listing's own words where possible.

EXAMPLES
Listing: "Freehold retail unit, former Co-op convenience store, A1 use class
throughout, retains chiller cabinets and shelving, vacant possession."
-> Food Store | High | "Former Co-op convenience store with A1 use class and
retained food-retail fit-out; an established food-store unit, currently vacant."

Listing: "Mixed-use building; ground-floor commercial unit let to Sainsbury's;
sale is of the airspace development rights to build three apartments above."
-> None | Medium | "Sainsbury's is a sitting tenant; the asset sold is airspace
development rights for flats, not the food-retail unit itself."

Listing: "Late 16th-century Suffolk freehouse pub, detached period property,
large car park and trade garden, popular village with primary and secondary
school."
-> Food Store | Low | "A public house, a named food-store conversion target;
this is potential rather than current food-retail use, hence low confidence."

Listing: "Mixed-use investment, two ground-floor units let to a vape retailer and
a hairdresser, four flats above, no current consent for childcare or education
use."
-> None | High | "Vape and hairdresser retail units with residential above; the
listing explicitly states no childcare or education consent."
"""

# Tool schema: the model must return exactly this shape, with enum-locked fields.
CLASSIFY_TOOL: dict[str, Any] = {
    "name": "record_classification",
    "description": "Record the classification for one property listing.",
    "input_schema": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": ["Nursery", "SEN School", "Food Store", "None"],
                "description": "The single best-fit category.",
            },
            "confidence": {
                "type": "string",
                "enum": ["High", "Medium", "Low"],
                "description": "How strongly the evidence supports the category.",
            },
            "reasoning": {
                "type": "string",
                "description": "One sentence citing the deciding signal.",
            },
        },
        "required": ["category", "confidence", "reasoning"],
    },
}

FALLBACK = {
    "category": "None",
    "confidence": "Low",
    "reasoning": "Could not obtain a valid classification for this listing.",
}


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

def _extract_result(response: Any) -> dict[str, str] | None:
    """Pull the tool-use block out of the response and validate its fields."""
    for block in response.content:
        if getattr(block, "type", None) == "tool_use":
            data = block.input
            if (
                isinstance(data, dict)
                and data.get("category") in VALID_CATEGORIES
                and data.get("confidence") in VALID_CONFIDENCE
                and isinstance(data.get("reasoning"), str)
                and data["reasoning"].strip()
            ):
                return {
                    "category": data["category"],
                    "confidence": data["confidence"],
                    "reasoning": data["reasoning"].strip(),
                }
    return None


def classify_listing(
    client: Anthropic,
    listing: Listing,
    model: str = DEFAULT_MODEL,
    max_attempts: int = 2,
) -> dict[str, str]:
    """Classify one listing. Retries once on a bad/empty response, then falls back."""
    evidence = listing.evidence().strip()
    if not evidence:
        return {
            "category": "None",
            "confidence": "Low",
            "reasoning": "No usable listing text to classify.",
        }

    for _ in range(max_attempts):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=300,
                temperature=0,  # repeatable: same listing -> same result
                system=SYSTEM_PROMPT,
                tools=[CLASSIFY_TOOL],
                tool_choice={"type": "tool", "name": "record_classification"},
                messages=[{"role": "user", "content": evidence}],
            )
        except Exception as exc:  # network / API error - try again, then fall back
            print(f"  ! API error for {listing.listing_id}: {exc}")
            continue

        result = _extract_result(response)
        if result is not None:
            return result

    return dict(FALLBACK)