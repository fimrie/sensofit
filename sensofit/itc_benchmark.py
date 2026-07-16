"""Cycle-level Creoptix versus ITC benchmark.

Creoptix exports one fitted row per channel.  This benchmark first reduces
those rows to one row per experimental cycle, then compares the resulting
cycle-level KD values with the per-compound ITC reference.  Control cycles are
reported separately because the supplied ITC table has no control KD and the
repeated control measurements are most useful as a fit-quality benchmark.

The benchmark is deliberately data-file driven.  The raw Creoptix and ITC
files are not packaged with the repository; callers pass their local paths to
the CLI or to :func:`run_itc_benchmark`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


CYCLE_KEY = ["source_file", "rk_serie_id", "cycle_index"]
ITC_NAME_COLUMN = "Molecule Name"
DEFAULT_ITC_KD_COLUMN = (
    "EVA71-2A-protease_ITC_Diamond: KD (uM)"
)


@dataclass(frozen=True)
class ItcBenchmarkResult:
    """All private, generated tables from one benchmark run."""

    cycles: pd.DataFrame
    control_cycles: pd.DataFrame
    other_compound_cycles: pd.DataFrame
    itc_reference: pd.DataFrame
    control_summary: dict[str, Any]
    other_compound_summary: dict[str, Any]
    compound_summary: pd.DataFrame
    unmatched_compounds: pd.DataFrame


def normalize_compound_id(value: object) -> str:
    """Normalize names used by Creoptix and CDD for joining.

    The current Creoptix export uses names such as ``ASAP-0041778-001``
    while the ITC table uses ``ASAP-0041778``.  Only a trailing three-digit
    replicate suffix is removed; the original display name is retained in
    generated tables.
    """
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    return re.sub(r"-\d{3}$", "", text)


def _canonical_integerish(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if np.isfinite(number) and number.is_integer():
        return str(int(number))
    return text


def _coerce_bool(value: object) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value == 1:
            return True
        if value == 0:
            return False
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    return None


def _require_columns(
    frame: pd.DataFrame, required: set[str], label: str
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def prepare_creoptix_fits(fits: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a Creoptix fit export.

    ``KD_uM`` is preferred, but an export containing only molar ``KD`` is
    accepted.  Rows marked ``success=False`` are excluded during cycle
    aggregation.  If ``success`` is absent, finite positive KD rows are
    treated as usable.
    """
    required = set(CYCLE_KEY + ["channel", "compound", "rmse"])
    if "KD_uM" not in fits and "KD" not in fits:
        raise ValueError("Creoptix fits need either 'KD_uM' or 'KD'")
    _require_columns(fits, required, "Creoptix fit table")

    prepared = fits.copy()
    prepared["source_file"] = prepared["source_file"].map(
        lambda value: Path(str(value)).name
    )
    prepared["rk_serie_id"] = prepared["rk_serie_id"].map(
        _canonical_integerish
    )
    prepared["cycle_index"] = prepared["cycle_index"].map(
        _canonical_integerish
    )
    prepared["channel"] = prepared["channel"].astype(str).str.strip()
    prepared["compound_id"] = prepared["compound"].map(normalize_compound_id)
    if prepared["compound_id"].eq("").any():
        raise ValueError("Creoptix fit table contains a missing compound")

    if "KD_uM" in prepared:
        prepared["KD_uM"] = pd.to_numeric(
            prepared["KD_uM"], errors="coerce"
        )
    else:
        prepared["KD_uM"] = pd.to_numeric(
            prepared["KD"], errors="coerce"
        ) * 1e6
    prepared["rmse"] = pd.to_numeric(prepared["rmse"], errors="coerce")

    if "success" in prepared:
        raw_success = prepared["success"]
        success = raw_success.map(_coerce_bool)
        invalid = raw_success.notna() & success.isna()
        if invalid.any():
            raise ValueError("Creoptix 'success' contains an unrecognised value")
        # Some exports use a blank success field for failed/unfitted rows.
        prepared["success"] = success.fillna(False).astype(bool)
    else:
        prepared["success"] = True

    prepared["usable"] = (
        prepared["success"]
        & np.isfinite(prepared["KD_uM"])
        & prepared["KD_uM"].gt(0)
    )
    return prepared


def _root_mean_square(values: pd.Series | np.ndarray) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if numeric.empty:
        return np.nan
    return float(np.sqrt(np.mean(np.square(numeric.to_numpy(float)))))


def aggregate_creoptix_cycles(fits: pd.DataFrame) -> pd.DataFrame:
    """Reduce channel-level fits to one row per Creoptix cycle.

    KD is the median of usable channel fits.  Channel RMSE is pooled as the
    root mean square of the channel RMSE values, which preserves the meaning
    of an RMSE when a cycle has more than one flow channel.  A cycle remains a
    separate observation even when the same compound appears in many cycles.
    """
    prepared = prepare_creoptix_fits(fits)
    usable = prepared.loc[prepared["usable"]].copy()
    if usable.empty:
        return pd.DataFrame(
            columns=CYCLE_KEY
            + [
                "compound_id",
                "compound",
                "compound_type",
                "is_control",
                "n_fit_rows",
                "n_channels",
                "cycle_KD_uM",
                "cycle_KD_uM_mean",
                "cycle_rmse",
                "cycle_rmse_mean",
            ]
        )

    compounds_per_cycle = usable.groupby(CYCLE_KEY)["compound_id"].nunique()
    if compounds_per_cycle.gt(1).any():
        bad_cycles = compounds_per_cycle.loc[
            compounds_per_cycle.gt(1)
        ].index.tolist()
        raise ValueError(
            "a Creoptix cycle contains more than one compound: "
            f"{bad_cycles}"
        )

    group_columns = CYCLE_KEY + ["compound_id"]
    aggregations: dict[str, tuple[str, str | Callable]] = {
        "compound": ("compound", "first"),
        "n_fit_rows": ("channel", "size"),
        "n_channels": ("channel", "nunique"),
        "cycle_KD_uM": ("KD_uM", "median"),
        "cycle_KD_uM_mean": ("KD_uM", "mean"),
        "cycle_rmse": ("rmse", _root_mean_square),
        "cycle_rmse_mean": ("rmse", "mean"),
    }
    if "compound_type" in usable:
        aggregations["compound_type"] = ("compound_type", "first")

    cycles = usable.groupby(group_columns, as_index=False).agg(**aggregations)
    if "compound_type" not in cycles:
        cycles["compound_type"] = ""
    cycles["compound_type"] = cycles["compound_type"].fillna("").astype(str)
    cycles["is_control"] = cycles["compound_id"].eq("control") | cycles[
        "compound_type"
    ].str.strip().str.lower().eq("controlsample")
    return cycles.sort_values(CYCLE_KEY).reset_index(drop=True)


def _resolve_itc_kd_column(frame: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in frame:
            raise ValueError(f"ITC KD column not found: {requested!r}")
        return requested
    if DEFAULT_ITC_KD_COLUMN in frame:
        return DEFAULT_ITC_KD_COLUMN
    candidates = [
        column
        for column in frame.columns
        if "kd" in str(column).lower() and "um" in str(column).lower()
    ]
    if len(candidates) != 1:
        raise ValueError(
            "could not identify a unique ITC KD (uM) column; pass "
            "--itc-kd-column explicitly"
        )
    return candidates[0]


def load_itc_reference(
    path: str | Path,
    *,
    kd_column: str | None = None,
) -> pd.DataFrame:
    """Load ITC rows and collapse repeated measurements by median KD."""
    frame = pd.read_csv(path)
    _require_columns(frame, {ITC_NAME_COLUMN}, "ITC table")
    kd_column = _resolve_itc_kd_column(frame, kd_column)
    reference = pd.DataFrame(
        {
            "compound_id": frame[ITC_NAME_COLUMN].map(normalize_compound_id),
            "itc_molecule_name": frame[ITC_NAME_COLUMN],
            "itc_KD_uM_raw": pd.to_numeric(
                frame[kd_column], errors="coerce"
            ),
        }
    )
    valid = reference.loc[
        reference["compound_id"].ne("")
        & np.isfinite(reference["itc_KD_uM_raw"])
        & reference["itc_KD_uM_raw"].gt(0)
    ].copy()
    if valid.empty:
        raise ValueError("ITC table contains no finite positive KD values")

    grouped = valid.groupby("compound_id", as_index=False).agg(
        itc_molecule_name=("itc_molecule_name", "first"),
        itc_n_measurements=("itc_KD_uM_raw", "size"),
        itc_KD_uM=("itc_KD_uM_raw", "median"),
        itc_KD_uM_min=("itc_KD_uM_raw", "min"),
        itc_KD_uM_max=("itc_KD_uM_raw", "max"),
    )
    return grouped.sort_values("compound_id").reset_index(drop=True)


def _correlation(
    function: Callable, x: pd.Series, y: pd.Series
) -> float:
    finite = np.isfinite(x.to_numpy(float)) & np.isfinite(y.to_numpy(float))
    x_values = x.to_numpy(float)[finite]
    y_values = y.to_numpy(float)[finite]
    if len(x_values) < 2:
        return np.nan
    if np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return np.nan
    result = function(x_values, y_values)
    statistic = result.statistic if hasattr(result, "statistic") else result[0]
    return float(statistic)


def _control_summary(control_cycles: pd.DataFrame) -> dict[str, Any]:
    rmse = pd.to_numeric(control_cycles.get("cycle_rmse"), errors="coerce")
    kd = pd.to_numeric(control_cycles.get("cycle_KD_uM"), errors="coerce")
    finite_rmse = rmse[np.isfinite(rmse)]
    finite_kd = kd[np.isfinite(kd) & kd.gt(0)]
    return {
        "benchmark": "control",
        "n_cycles": int(len(control_cycles)),
        "n_channels": int(control_cycles.get("n_channels", pd.Series()).sum()),
        "fit_rmse": _root_mean_square(finite_rmse),
        "fit_rmse_mean": float(finite_rmse.mean()) if len(finite_rmse) else np.nan,
        "fit_rmse_median": (
            float(finite_rmse.median()) if len(finite_rmse) else np.nan
        ),
        "fit_rmse_p90": (
            float(finite_rmse.quantile(0.9)) if len(finite_rmse) else np.nan
        ),
        "fit_rmse_min": float(finite_rmse.min()) if len(finite_rmse) else np.nan,
        "fit_rmse_max": float(finite_rmse.max()) if len(finite_rmse) else np.nan,
        "cycle_KD_uM_median": (
            float(finite_kd.median()) if len(finite_kd) else np.nan
        ),
    }


def _other_compound_summary(
    other_cycles: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    matched = other_cycles.loc[other_cycles["itc_match"]].copy()
    predicted = pd.to_numeric(matched["cycle_KD_uM"], errors="coerce")
    reference = pd.to_numeric(matched["itc_KD_uM"], errors="coerce")
    finite = (
        np.isfinite(predicted)
        & predicted.gt(0)
        & np.isfinite(reference)
        & reference.gt(0)
    )
    matched = matched.loc[finite].copy()
    predicted = predicted.loc[finite]
    reference = reference.loc[finite]
    matched["creoptix_log10_KD_uM"] = np.log10(predicted)
    matched["itc_log10_KD_uM"] = np.log10(reference)
    matched["log10_KD_error"] = (
        matched["creoptix_log10_KD_uM"] - matched["itc_log10_KD_uM"]
    )
    matched["KD_error_uM"] = predicted - reference

    summary = {
        "benchmark": "other_compounds",
        "n_cycles_available": int(len(other_cycles)),
        "n_cycles_matched": int(len(matched)),
        "n_compounds_matched": int(matched["compound_id"].nunique()),
        "n_channels_matched": int(matched["n_channels"].sum()),
        "kd_rmse_log10_uM": _root_mean_square(matched["log10_KD_error"]),
        "kd_rmse_uM": _root_mean_square(matched["KD_error_uM"]),
        "spearman_rho": _correlation(
            spearmanr,
            matched["creoptix_log10_KD_uM"],
            matched["itc_log10_KD_uM"],
        ),
        "pearson_r": _correlation(
            pearsonr,
            matched["creoptix_log10_KD_uM"],
            matched["itc_log10_KD_uM"],
        ),
        "cycle_fit_rmse_median": (
            float(matched["cycle_rmse"].median())
            if matched["cycle_rmse"].notna().any()
            else np.nan
        ),
    }

    compound_summary = matched.groupby("compound_id", as_index=False).agg(
        compound=("compound", "first"),
        n_cycles=("cycle_index", "size"),
        creoptix_KD_uM_median=("cycle_KD_uM", "median"),
        itc_KD_uM=("itc_KD_uM", "first"),
        log10_KD_error_median=("log10_KD_error", "median"),
        cycle_fit_rmse_median=("cycle_rmse", "median"),
    )
    return summary, compound_summary.sort_values("compound_id")


def build_itc_benchmark(
    creoptix_fits: pd.DataFrame,
    itc_reference: pd.DataFrame,
) -> ItcBenchmarkResult:
    """Build both benchmark tables from already-loaded dataframes."""
    _require_columns(
        itc_reference,
        {
            "compound_id",
            "itc_KD_uM",
        },
        "ITC reference table",
    )
    if itc_reference["compound_id"].duplicated().any():
        raise ValueError("ITC reference table must have one row per compound")

    cycles = aggregate_creoptix_cycles(creoptix_fits)
    control = cycles.loc[cycles["is_control"]].copy()
    other = cycles.loc[~cycles["is_control"]].copy()
    other = other.merge(
        itc_reference,
        on="compound_id",
        how="left",
        validate="many_to_one",
    )
    other["itc_match"] = other["itc_KD_uM"].notna()
    other_summary, compound_summary = _other_compound_summary(other)

    unmatched = other.loc[~other["itc_match"]].groupby(
        "compound_id", as_index=False
    ).agg(
        compound=("compound", "first"),
        n_cycles=("cycle_index", "size"),
    )
    return ItcBenchmarkResult(
        cycles=cycles,
        control_cycles=control.reset_index(drop=True),
        other_compound_cycles=other.sort_values(CYCLE_KEY).reset_index(
            drop=True
        ),
        itc_reference=itc_reference.copy(),
        control_summary=_control_summary(control),
        other_compound_summary=other_summary,
        compound_summary=compound_summary,
        unmatched_compounds=unmatched.sort_values("compound_id").reset_index(
            drop=True
        ),
    )


def run_itc_benchmark(
    creoptix_fits: str | Path,
    itc_data: str | Path,
    *,
    itc_kd_column: str | None = None,
) -> ItcBenchmarkResult:
    """Load local fit/ITC files and build the cycle-level benchmark."""
    fit_frame = pd.read_csv(creoptix_fits)
    reference = load_itc_reference(itc_data, kd_column=itc_kd_column)
    return build_itc_benchmark(fit_frame, reference)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_itc_benchmark_outputs(
    result: ItcBenchmarkResult,
    output_directory: str | Path,
    *,
    manifest: dict[str, Any] | None = None,
) -> Path:
    """Write generated tables and metrics to a local output directory."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    result.control_cycles.to_csv(output / "control_cycles.csv", index=False)
    result.other_compound_cycles.to_csv(
        output / "other_compound_cycles.csv", index=False
    )
    result.itc_reference.to_csv(output / "itc_reference.csv", index=False)
    result.compound_summary.to_csv(
        output / "compound_summary.csv", index=False
    )
    result.unmatched_compounds.to_csv(
        output / "unmatched_compounds.csv", index=False
    )
    pd.DataFrame([result.control_summary]).to_csv(
        output / "control_summary.csv", index=False
    )
    pd.DataFrame([result.other_compound_summary]).to_csv(
        output / "other_compound_summary.csv", index=False
    )

    metrics: dict[str, Any] = {
        "control": result.control_summary,
        "other_compounds": result.other_compound_summary,
        "n_cycles_total": len(result.cycles),
        "n_itc_reference_compounds": len(result.itc_reference),
        "n_unmatched_fit_compounds": len(result.unmatched_compounds),
    }
    with (output / "metrics.json").open("w") as handle:
        json.dump(_json_safe(metrics), handle, indent=2, allow_nan=False)
    if manifest is not None:
        with (output / "manifest.json").open("w") as handle:
            json.dump(_json_safe(manifest), handle, indent=2, allow_nan=False)
    return output


def _default_output_directory() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("runs") / f"itc_benchmark_{stamp}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sensofit.itc_benchmark",
        description="Run the cycle-level Creoptix versus ITC benchmark.",
    )
    parser.add_argument("--creoptix-fits", required=True)
    parser.add_argument("--itc-data", required=True)
    parser.add_argument(
        "--itc-kd-column",
        default=None,
        help="Override automatic ITC KD (uM) column detection.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Default: runs/itc_benchmark_<timestamp>",
    )
    args = parser.parse_args(argv)

    result = run_itc_benchmark(
        args.creoptix_fits,
        args.itc_data,
        itc_kd_column=args.itc_kd_column,
    )
    output = write_itc_benchmark_outputs(
        result,
        args.output or _default_output_directory(),
        manifest={
            "created": datetime.now(timezone.utc).isoformat(),
            "creoptix_fits": str(Path(args.creoptix_fits).resolve()),
            "itc_data": str(Path(args.itc_data).resolve()),
            "cycle_key": CYCLE_KEY,
            "cycle_KD_aggregation": "median across usable channels",
            "cycle_rmse_aggregation": "pooled root mean square across channels",
            "itc_duplicate_aggregation": "median KD per normalized compound",
            "comparison_scale": "log10(KD_uM)",
        },
    )
    print(pd.DataFrame([result.control_summary]).to_string(index=False))
    print(pd.DataFrame([result.other_compound_summary]).to_string(index=False))
    print(f"\nResults written to {output.resolve()}")


if __name__ == "__main__":
    main()
