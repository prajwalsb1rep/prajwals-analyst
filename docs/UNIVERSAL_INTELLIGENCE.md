# Universal intelligence v0.2

## First principles
The experience remains upload-only. The engine returns a dashboard, evidence, and actionable investigations without requiring user role, sector, prompt, or column mapping. If semantic evidence is insufficient, return a statistical overview; never invent a KPI.

## Design
CSV parser and safe cleaning → schema profile → shared metric registry → domain eligibility → validated aggregate/ratio operators → diagnostic comparisons → evidence and limitations → presentation. The registry is independent of React and charts. Paid-media and explicit count-ratio packs use the same guarded calculations. Commerce remains a separate, tested module. No external inference or dataset transfer. New domain packs require clear field aliases, scope checks, numerator/denominator rules, and golden fixtures.

## Paid media
Recognize Meta/LinkedIn-style headers, currency suffixes, campaign/ad levels, spend, impressions, clicks, lead/purchase/conversion fields. Recalculate CTR, CPC, CPM, event costs and reported ROAS from totals. Suppress totals when duplicate reporting keys, likely summary rows, incomplete entity IDs, overlapping intervals or mixed currencies create ambiguity. Do not sum reach or frequency. Never equate arbitrary Results with purchases or leads. Compare compatible objectives and attribution settings when provided. Flag material zero-outcome spend, efficiency gaps, budget-to-outcome imbalance, and two complete seven-day periods where available. Evidence is descriptive; not causal, not a guarantee of scaling or incrementality.

## Domain breadth
Reusable ratio definitions for manufacturing defects, delivery timeliness, support resolution and sales win rate with explicit dimension/period grain and valid denominators. Unknown or ambiguous schemas use exploratory charts. Full role/sector independence is not established. No inferred role selection, no LLM, no DuckDB-WASM yet; browser worker remains the execution boundary. Future work: universal grain inference, typed semantic contracts for commerce and all domains, cohort analysis, finance, HR, robust date and locale parsing, attribution-aware segmentation, benchmark fixtures, browser accessibility and performance, dependency audit, reproducible lockfile. Existing 20 MB / 2m-cell limit remains.

## Release gates
Regression tests cover native-like exports, mixed currencies, duplicate and summary rows, overlapping periods, incompatible objectives, missing attribution, zero denominators, non-additive unique audiences, weighted rates, commerce preservation and generic fallback. Production readiness requires real platform exports, browser tests, dependency security review, and larger multi-sector benchmark corpus. No zero-error guarantee: report assumptions and suppress invalid metrics.
