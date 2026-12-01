# ALTAIR V2 blueprint

## Product requirement
CSV in, autonomous analytics out. No mandatory configuration. Dashboard before any optional question. Unknown schema produces descriptive analysis, not invented domain facts. Quality findings and assumptions accompany the dashboard. Target fixed infrastructure cost zero within free-tier restrictions.

## Architecture
Static React/TypeScript + custom CSS interface served by Vercel. Dedicated browser worker handles ingestion, profiling, semantic classification, metric eligibility, statistical discovery and chart planning. ECharts renders chart specifications. The initial pure JS analytical core is a reference implementation to validate the workflow and formulas. Next, migrate query-intensive calculations to DuckDB-WASM in a worker using validated typed plans, locally bundled WASM assets and bounded memory. Keep the analytical contracts independent of renderer and engine. Optional LLM only for planning/narration after validation; not required. No cloud data storage, auth, or paid API in initial release.

## Metric and visualization rules
Identifiers are not additive. Revenue is distinct from cost. Ratios use sums of validated numerators and denominators, never unweighted means of row ratios. Unknown units are displayed without a currency symbol. Missing numerator/denominator data suppresses the ratio. Explicitly label assumptions about grain and units. Use record counts for categories without valid measures; put omitted categories in an aggregate bucket. Date series use calendar months and label excluded missing dates; later fill gaps only with a justified rule. Numeric distributions use bounded bins, robust IQR outlier candidates and Pearson association on complete pairs. No causal claims. Use chart titles, units, legends, accessible tabular equivalents, and responsive layouts. Prioritize top findings rather than every column.

## Security and privacy
CSV strings are untrusted data; display as text, no HTML injection. No network transfers of source data, no remote scripts or analytics tags. Bound size, rows and cells; terminate a worker on cancellation. Exports are explicitly user-initiated. Future SQL uses an allowlisted query plan and bound parameters, no arbitrary model-executed code. Future file storage requires a separate user decision. Document browser memory limits and avoid promising unlimited capacity.

## Test strategy
Current tests cover quoted fields, malformed and empty input, duplicate headers, unknown numeric columns, IDs, missing ratios, invalid dates, category-only data and marketing ratios. Next: golden datasets across domains, locale dates and number parsing, mixed currencies and grain, unique order IDs, duplicate rows, negative values and returns, precision/overflow, time zones, high cardinality, chart accuracy, accessibility, responsive and worker cancellation tests. Test local privacy with network inspection, benchmark 1/10/20 MB on defined hardware. Add lockfile and reviewed CI checks. Target 100 varied fixture datasets before broad release.

## Roadmap
1. Vertical slice and design (this branch).
2. Verified Vercel preview and browser QA; lockfile and CI.
3. DuckDB-WASM integration, bounded profiling and query plans.
4. Stronger semantic confidence, locale handling, metric provenance, financial/sales/operations templates and generic fallback.
5. Intelligent chart ranking, cross-filtering, time trends and actionable insights with evidence.
6. Export/reporting, benchmarks, regression corpus and security review.
7. Optional natural-language follow-ups, local or consented provider; never a requirement.

## Acceptance
One upload; no mandatory prompts; correct and reproducible numbers; clear assumptions and limitations; graceful errors; useful unknown-schema dashboard; no compulsory paid services. A preview is not a production acceptance test.
