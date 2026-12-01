# ALTAIR V2 — technical preview

Upload CSV → automated profiling → dashboard. No required signup, mapping, prompt, server, or paid AI. This is the first vertical slice, not a production-ready general-purpose analyst.

## Run
Use Node 22. In this directory: npm install, npm test, npm run dev, npm run build. For Vercel, select the Vite framework and set root directory to web. Use a preview deployment from revival/v2; do not change the legacy Streamlit deployment. Hobby is personal/noncommercial only. No environment secrets are needed.

## What works in the source
CSV parsing (UTF-8, quoted cells, comma/semicolon/tab), schema profiling, exact duplicate and missing-value reporting, conservative role inference, additive metric and ratio eligibility, distributions, category counts, record trends, paired correlation, automatic charts, insights, export, sample dataset, light/dark themes. Analysis runs in a dedicated browser worker; the original CSV is not uploaded. No cloud telemetry or persistence. Input limits: 20 MB, 250k rows, 200 columns, 2m cells. The file is kept only in memory; clearing or reloading removes it from the workspace.

## Limitations
This first slice uses a dependency-free deterministic JavaScript engine, not DuckDB-WASM yet. React is TSX; core engine is JS for direct Node regression tests. No LLM, causal inference, currency conversion, fiscal-calendar logic, date timezone normalization, cross-filtering, multi-file joins, or general forecasting. Only unambiguous ISO calendar dates and plain decimal numbers are typed automatically. Currency-formatted and mixed numeric columns remain categorical, deliberately avoiding unsafe coercion. Domain metrics assume additive comparable rows and are explicitly labeled inferred; totals are withheld for missing/negative values. Duplicates are retained. Date charts show observed months only. Exact duplicate detection is memory intensive. Chart data export includes plotted labels and sample scatter points; treat export as sensitive. The initial code has direct logic tests; full build, browser and accessibility verification is required before release. Generate a reviewed package lockfile and verify dependency security before production.
