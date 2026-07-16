"""Tests for the cycle-level Creoptix versus ITC benchmark."""

import numpy as np
import pandas as pd

from sensofit.itc_benchmark import (
    aggregate_creoptix_cycles,
    build_itc_benchmark,
    load_itc_reference,
    write_itc_benchmark_outputs,
)


def _fits():
    return pd.DataFrame(
        [
            # ControlSample is identified as control even with a non-control
            # display name, and is kept separate from the ITC comparison.
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 10,
                "channel": "FC2-FC1",
                "compound_type": "ControlSample",
                "compound": "control",
                "KD_uM": 1.0,
                "rmse": 1.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 10,
                "channel": "FC3-FC1",
                "compound_type": "ControlSample",
                "compound": "control",
                "KD_uM": 3.0,
                "rmse": 2.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 11,
                "channel": "FC2-FC1",
                "compound_type": "ControlSample",
                "compound": "control",
                "KD_uM": 4.0,
                "rmse": 1.0,
                "success": True,
            },
            # Two cycles of the same sample must remain two observations.
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 20,
                "channel": "FC2-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000001-001",
                "KD_uM": 1.0,
                "rmse": 1.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 20,
                "channel": "FC3-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000001-001",
                "KD_uM": 2.0,
                "rmse": 1.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 20,
                "channel": "FC4-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000001-001",
                "KD_uM": 3.0,
                "rmse": 1.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 21,
                "channel": "FC2-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000001-001",
                "KD_uM": 2.0,
                "rmse": 1.0,
                "success": True,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 30,
                "channel": "FC2-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000002-001",
                "KD_uM": 10.0,
                "rmse": 1.0,
                "success": True,
            },
            # Failed rows are not allowed to influence a cycle-level fit.
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 30,
                "channel": "FC3-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000002-001",
                "KD_uM": 1000.0,
                "rmse": 100.0,
                "success": False,
            },
            {
                "source_file": "run.cxw",
                "rk_serie_id": 1,
                "cycle_index": 40,
                "channel": "FC2-FC1",
                "compound_type": "Sample",
                "compound": "ASAP-0000003-001",
                "KD_uM": 5.0,
                "rmse": 1.0,
                "success": True,
            },
        ]
    )


def _itc(tmp_path):
    path = tmp_path / "itc.csv"
    pd.DataFrame(
        {
            "Molecule Name": [
                "ASAP-0000001",
                "ASAP-0000001",
                "ASAP-0000002",
                "ASAP-0000003",
            ],
            "EVA71-2A-protease_ITC_Diamond: KD (uM)": [
                1.0,
                3.0,
                10.0,
                np.nan,
            ],
        }
    ).to_csv(path, index=False)
    return path


def test_cycle_aggregation_uses_median_kd_and_pooled_rmse():
    cycles = aggregate_creoptix_cycles(_fits())

    control = cycles.loc[cycles["is_control"]].iloc[0]
    assert control["cycle_KD_uM"] == 2.0
    np.testing.assert_allclose(control["cycle_rmse"], np.sqrt(2.5))

    sample = cycles.loc[cycles["cycle_index"].eq("20")].iloc[0]
    assert sample["cycle_KD_uM"] == 2.0
    assert len(cycles) == 6


def test_itc_benchmark_scores_each_matched_cycle_and_keeps_unmatched(tmp_path):
    reference = load_itc_reference(_itc(tmp_path))
    assert reference.loc[
        reference["compound_id"].eq("asap-0000001"), "itc_KD_uM"
    ].iloc[0] == 2.0
    assert "asap-0000003" not in set(reference["compound_id"])

    result = build_itc_benchmark(_fits(), reference)
    assert result.control_summary["n_cycles"] == 2
    assert result.control_summary["actual_reference"] == "control_cycle_median"
    np.testing.assert_allclose(
        result.control_summary["rmse_pKD"], np.log10(2.0) / 2.0
    )
    assert result.other_compound_summary["n_cycles_available"] == 4
    assert result.other_compound_summary["n_cycles_matched"] == 3
    assert result.other_compound_summary["n_compounds_matched"] == 2
    np.testing.assert_allclose(
        result.other_compound_summary["rmse_pKD"], 0.0
    )
    assert result.other_compound_summary["spearman_rho_pKD"] == 1.0
    np.testing.assert_allclose(
        result.other_compound_summary["pearson_r_pKD"], 1.0
    )
    assert {"predicted_pKD", "actual_pKD", "pKD_error"}.issubset(
        result.other_compound_cycles.columns
    )
    assert result.unmatched_compounds["compound_id"].tolist() == [
        "asap-0000003"
    ]


def test_output_writer_creates_private_benchmark_tables(tmp_path):
    result = build_itc_benchmark(_fits(), load_itc_reference(_itc(tmp_path)))
    output = write_itc_benchmark_outputs(
        result, tmp_path / "output", manifest={"test": True}
    )

    expected = {
        "control_cycles.csv",
        "other_compound_cycles.csv",
        "itc_reference.csv",
        "compound_summary.csv",
        "unmatched_compounds.csv",
        "control_summary.csv",
        "other_compound_summary.csv",
        "predicted_vs_actual.png",
        "metrics.json",
        "manifest.json",
    }
    assert {path.name for path in output.iterdir()} == expected
