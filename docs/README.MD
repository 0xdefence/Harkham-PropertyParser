# Harkalm Property Listing Classifier

A self-contained Python tool that reads messy commercial property-listing data and
classifies each listing into one of four categories — **Nursery**, **SEN School**,
**Food Store**, or **None** — using an LLM, then writes a structured, parseable result
alongside the original data.

The design goal is **calibrated** classification rather than confident classification:
a large share of real listings genuinely fit none of the target sectors, and several
deliberately hedge on use ("suitable for a variety of alternative uses"). The tool is
built to abstain or lower its confidence on weak signal rather than force a label.

---

## Architecture

```mermaid
flowchart TD
    A["listings.csv<br/>23 rows, 67 sparse columns"] --> B["Load<br/>pandas · all strings · NaN to empty"]
    B --> C["Canonical mapping<br/>coalesce fields · normalise id/price/tenure<br/>parse keyFeatures · populate 'other' bucket"]
    C --> D["Evidence assembly<br/>title + description + key_features<br/>+ sub_type + tenure"]
    D --> E["Classify<br/>LLM call · low temp · structured JSON output"]
    E --> F{"Valid<br/>result?"}
    F -->|yes| G["Result<br/>category · confidence · reasoning"]
    F -->|"no — retry once"| E
    F -->|"still invalid"| H["Safe fallback<br/>None / Low"]
    G --> I["Output writer<br/>JSON (+ original data)"]
    H --> I
```

The pipeline is deliberately linear and each stage is independently testable:

| Stage | Responsibility |
|---|---|
| **Load** | Read the CSV defensively — everything as strings, blanks normalised, no dtype assumptions. |
| **Canonical mapping** | Fit the messy, two-source data under one fixed wide schema. Unmapped-but-populated fields land in an `other` bucket so nothing is lost. |
| **Evidence assembly** | Build the single text blob the model reads, so its input is consistent regardless of which scraper a row came from. |
| **Classify** | One LLM call per listing with a tight system prompt; output is schema-constrained JSON, not free text. |
| **Validate / fallback** | Parse-check the result; retry once on failure, then fall back to a safe `None / Low`. The pipeline never crashes on a bad response. |
| **Output writer** | Write each listing's original fields plus `category`, `confidence`, and `reasoning`. |

---

## Project structure

```
harkham-propertyparser/
├── .env.example          # documents the required env var
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   └── listings.csv      # input
├── output/               # results written here
└── src/
    ├── schema.py         # canonical mapping + normalisation
    ├── classify.py       # prompt + LLM call + validation
    └── main.py           # orchestration
```

---

## Setup

Requires Python 3.10+ and an Anthropic API key.

```bash
# clone, then from the project root:
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# add your key
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

The key is read from `.env` via `python-dotenv` and is never committed (`.env` is gitignored).

---

## Usage

```bash
python src/main.py
```

By default it reads `data/listings.csv` and writes results to `output/results.json`.
Paths and model are configurable:

```bash
python src/main.py --input data/listings.csv --output output/results.json --model claude-sonnet-4-6
```

**Model choice:** the default is `claude-sonnet-4-6`. For a high-volume classifier
`claude-haiku-4-5-20251001` would be the cheaper, faster pick — but this dataset is small
(23 calls) and is judged on reasoning quality over the ambiguous cases, so the stronger
model is worth the few cents.

---

## Output format

Each record carries the original listing data plus the classification result:

```json
{
  "listing_id": "HK-F001",
  "category": "Food Store",
  "confidence": "High",
  "reasoning": "Former Co-op convenience store with A1 use class throughout; retains chiller cabinets and shelving. Current/established use is clearly food retail.",
  "title": "FOR SALE - Freehold former Co-op convenience store, Bicester",
  "...": "remaining original fields"
}
```

A hedge case is handled by *lowering confidence*, not by guessing. Here a property is a
genuine nursery, but only under flexible Use Class E rather than a sticky consent, so it
keeps the category at **Medium**:

```json
{
  "listing_id": "88930830",
  "category": "Nursery",
  "confidence": "Medium",
  "reasoning": "Currently configured and operated as a Nursery (Use Class E), offered vacant with flexibility for alternative E-class uses; the nursery use is not locked in by specific planning consent."
}
```

---

## Approach & design decisions

- **Canonical schema with an overflow bucket.** The source merges two scraper schemas
  across ~67 mostly-empty columns. Rather than a rigid model or a wall of nulls, every
  column is provably either *mapped* to a canonical field, captured in `other`, or in a
  documented `IGNORED_COLUMNS` set. The schema can grow by promoting a field out of
  `other` when it proves useful.

- **Only five fields are load-bearing.** `title`, `description`, `key_features`,
  `property_sub_type`, and `use_class` drive the decision; everything else is carried
  through for completeness but doesn't affect classification.

- **Reasoning rules, encoded in the prompt.** Classify on *current/established use and
  explicit planning consent*; treat "suitable for various uses" as a downgrade, not
  evidence; and separate the asset being sold from tenants, former uses, and nearby
  amenities. Confidence is tied to the *type* of evidence: sticky **D1/F1** consent or a
  trading business earns **High**, while a vacant property sitting in the broad,
  freely-interchangeable **Use Class E** (marketed across a range of E-class uses) keeps
  its category but drops to **Medium** — the use is not locked in.

- **Structured output over parsing.** The model returns schema-constrained JSON, so there
  is no fragile regex over free text. Invalid responses retry once, then fall back safely.

- **Graceful messy-data handling.** `keyFeatures` arrives as a stringified Python list
  (single-quoted, not JSON) and is parsed with `ast.literal_eval` inside a try/except;
  IDs and prices arrive as floats and are coerced; tenure is normalised to a fixed
  vocabulary.

---

## What I'd improve with more time

- A small labelled set of the clearest cases to measure agreement and catch prompt regressions.
- An optional database ingestion layer (a document store fits this sparse data well) plus a
  `docker-compose` for reproducibility — kept separate from the required file output.
- Prompt caching of the system prompt to cut cost if the dataset grew large.
- Confidence calibration checks on the hedge cases against a human review.