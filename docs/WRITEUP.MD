# Write-up — Harkalm Property Listing Classifier

## Assumptions

I classified each listing into exactly the four categories specified — **Nursery, SEN School, Food Store, None** — without inventing a fifth bucket.

I read Harkalm's requirements page and used it to define **Food Store** more broadly than "a shop that sells food":

- **Current or former food retail** (e.g. a former Co-op or Costcutter) → Food Store at **higher confidence** — stated use.
- **Harkalm's named conversion targets** (pubs, car showrooms, MOT centres, shopping parades) → Food Store at **Low confidence** — these are explicitly the kind of stock Harkalm acquires for food-store conversion.
- **Premises with a material food fit-out head-start** (e.g. a former café with a commercial kitchen) → Food Store at **Low confidence** — the existing kitchen/compliance fit-out gives a food operator a genuine head-start, but it is conversion potential, not current food retail.

**Nursery** and **SEN School** narrow Harkalm's broader educational/care stream to those two specific uses, so a generic medical centre or care home is **None**.

The classifier reads only the curated descriptive fields (title, description, key features, sub-type, tenure) — **not** the scraped metadata. This is deliberate: several listings carry nearby schools or food stores in their location metadata (e.g. an "SEN" training centre 0.2 miles away, a neighbouring Tesco), and feeding that to the model would cause location-based false positives.

## How I handled the ambiguous listings

The core test in this dataset is distinguishing **the asset being sold** from incidental detail in the copy.

- **Tenant vs asset** — a Camberwell listing prominently names "Sainsbury's", but the asset for sale is airspace development rights for flats; the supermarket is a sitting tenant. → **None**.
- **Name / neighbour false matches** — a unit on a street called "Premier Parade", near a Budgens, is actually a sunbed/tanning shop. I added an explicit rule so the model judges the unit's own use, not its address or its neighbours. → **None**.
- **Negation** — a mixed-use listing states "no consent for childcare, education, or food retail use"; the trigger words are present only to be excluded. → **None**.
- **Hedging language** — I treated "suitable for a variety of alternative uses" as a reason to *lower* confidence or choose None, never as positive evidence.
- **Use Class E flexibility** — a property "currently operated as a nursery" but offered vacant under the broad, freely-interchangeable Use Class E, marketing a range of E-class alternatives, keeps the **Nursery** label but drops to **Medium**: the use is not locked in by a specific planning consent. This deliberately separates it from a nursery held under sticky **D1/F1** consent (which stays High) and from a trading, Ofsted-rated nursery (also High).

**Confidence tracks the type of evidence**, not just how clear the read is:

- **High** — an explicit, stated, current use, or *specific sticky planning consent* (e.g. D1/F1 nursery or school consent, or a trading business). A clear read deserves High, including a confident None for clearly industrial or land listings.
- **Medium** — the right category but the evidence is softer: a vacant former use, "suitable for a variety of uses", genuinely competing uses, **or** a vacant property whose use sits in the broad Use Class E and is marketed across a range of E-class alternatives (the current use is not locked in).
- **Low** — the label rests on inference rather than a stated fact (the conversion targets and food fit-out head-start cases).

The Use Class E distinction matters because Class E lets a use flip freely between retail, office, nursery, clinic, and more. A vacant Class-E "nursery" is one tenancy away from being an office, so it earns the category but not High confidence — whereas a **former Costcutter** stays a High-confidence **Food Store** because that rests on a *stated former retail use* (RULE 4), not a Class-E flexibility argument.

Throughout, I prioritised abstaining well over forcing a confident label — roughly half the dataset is genuinely None, and a confident wrong answer is worse than a well-reasoned None.

## What I'd improve with more time

- **Fixtures for tests** — the current regression suite runs against the real sample CSV; I'd swap in a small hand-built fixture so tests don't depend on data that might change.
- **A labelled eval set** — a handful of agreed-correct cases to measure prompt changes quantitatively and catch regressions, rather than eyeballing the diff.
- **Prompt caching** — cache the system prompt if the dataset scaled to thousands of listings, to cut cost.
- **Optional ingestion layer** — a document store suits this sparse, heterogeneous, multi-source data well; I'd add it behind the required file output as a "how this scales" layer, with a `docker-compose` for reproducibility.