# Creoptix versus ITC benchmark

This benchmark compares local Creoptix fit exports with the ITC table in
`data/2026-06-12-A71EV2A_ITC_CDD.csv`. The raw ITC table and Creoptix fit
exports are private inputs and are intentionally not committed.

## Definition

Creoptix writes one row per flow channel. The benchmark reduces those rows to
one observation per `(source_file, rk_serie_id, cycle_index)`:

- cycle KD is the median of the usable channel KD values;
- cycle fit RMSE is the pooled root-mean-square of channel RMSE values;
- failed fits and non-positive/non-finite KD values are excluded;
- repeated cycles of the same compound remain separate observations.

All benchmark scores use pKD, defined as `-log10(KD_M)`. The channel/cycle
fit RMSE is retained as a diagnostic column, but is not used as a benchmark
score.

Creoptix identifiers such as `ASAP-0041778-001` are joined to ITC names such
as `ASAP-0041778` by removing only the trailing three-digit suffix. Repeated
ITC measurements for a compound are represented by their median KD, with the
measurement count and range retained in `itc_reference.csv`.

The control benchmark is a reproducibility benchmark because the supplied ITC
table has no control KD. Its actual pKD reference is the median control pKD
across cycles, and its primary metric is pKD RMSE against that reference.
`control_cycles.csv` contains the predicted and actual pKD values used for the
score.

The other-compound benchmark scores every matched Creoptix cycle, so compounds
measured in multiple cycles contribute multiple cycle-level observations. It
reports:

- `rmse_pKD`: RMSE between predicted Creoptix pKD and actual ITC pKD;
- `spearman_rho_pKD` and `pearson_r_pKD`: correlations on those pKD values.

`other_compound_cycles.csv` includes unmatched
Creoptix compounds with `itc_match=False`; those rows are excluded from the
summary metrics and listed in `unmatched_compounds.csv`.

## Run

For the current local export:

```bash
MPLCONFIGDIR=/tmp/matplotlib-cache conda run --no-capture-output -n sensofit \
  python -m sensofit.itc_benchmark \
  --creoptix-fits data/data_for_diamond_meeting_2026_07_14/all_data.csv \
  --itc-data data/2026-06-12-A71EV2A_ITC_CDD.csv \
  --output /private/tmp/itc_benchmark_current
```

The output directory contains the cycle-level tables, per-compound summary,
two one-row benchmark summaries, `predicted_vs_actual.png`, `metrics.json`,
and a manifest describing the aggregation choices. Keep the output directory
private as well; it includes the fitted and ITC-derived values.
