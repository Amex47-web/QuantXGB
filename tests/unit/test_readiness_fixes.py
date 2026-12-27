"""Regression tests for the pre-training audit fixes."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from quantxgb.config import AppConfig, MacroFeatureSpec
from quantxgb.ingestion.normalize import CORRECTION_SCHEMA, apply_dividend_corrections
from quantxgb.ingestion.store import CuratedStore
from quantxgb.research import dataset as dataset_mod
from quantxgb.research.dataset import StaleFeaturesError, assemble, load_dataset, save_dataset
from quantxgb.research.walk_forward import _shuffle_labels
from quantxgb.synthetic import SyntheticData
from quantxgb.tracking.trial_log import TrialLog
from quantxgb.validation.point_in_time import macro_feature_table


def test_hash_ignores_status_but_not_values(base_config: AppConfig) -> None:
    lab = base_config.labels
    frozen = base_config.model_copy(update={"labels": lab.model_copy(update={"status": "frozen"})})
    changed = base_config.model_copy(update={"labels": lab.model_copy(update={"horizon": 5})})
    assert frozen.section_hash("labels") == base_config.section_hash("labels")
    assert changed.section_hash("labels") != base_config.section_hash("labels")


def test_monthly_transform_uses_calendar_months_across_a_gap() -> None:
    months = pl.date_range(dt.date(2024, 1, 1), dt.date(2025, 12, 1), "1mo", eager=True)
    level = [100.0 + i for i in range(24)]
    df = pl.DataFrame({"observed_on": months, "value": level}).with_columns(
        pl.lit("CPI").alias("series_id"),
        pl.lit(True).alias("revised"),
        pl.lit(dt.date(2026, 1, 13)).alias("realtime_start"),
        pl.lit(dt.date(9999, 12, 31)).alias("realtime_end"),
    )
    sessions = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(60)]
    spec = MacroFeatureSpec(name="yoy", series="CPI", transform="pct_change", periods=12)
    gap = df.filter(pl.col("observed_on") != dt.date(2025, 10, 1))
    for frame in (df, gap):  # the unpublished month must not stretch the window to 13 months
        t = macro_feature_table(frame, [spec], sessions, revised_lag_sessions=1)
        assert t["value"].to_list() == [pytest.approx(level[23] / level[11] - 1)]


def test_dividend_correction_applies_only_to_the_documented_bar() -> None:
    d = [dt.date(2012, 10, 31), dt.date(2012, 11, 1)]
    raw = pl.DataFrame({"date": d, "close": [92.0, 92.54], "dividends": [0.0, 0.0]})
    fix = pl.DataFrame(
        [("HYG", d[1], 92.54, 0.0, 0.5105, "sponsor")], schema=CORRECTION_SCHEMA, orient="row"
    )
    out, applied, unmatched = apply_dividend_corrections(raw, "HYG", fix)
    assert out["dividends"].to_list() == [0.0, 0.5105]
    assert applied == [d[1]] and unmatched == []
    assert raw["dividends"].to_list() == [0.0, 0.0]
    fixed_by_vendor = raw.with_columns(pl.Series("dividends", [0.0, 0.51]))
    out, applied, unmatched = apply_dividend_corrections(fixed_by_vendor, "HYG", fix)
    assert out["dividends"].to_list() == [0.0, 0.51]
    assert applied == [] and unmatched == [d[1]]
    assert apply_dividend_corrections(raw, "TLT", fix)[1:] == ([], [])


def test_stale_feature_build_is_rejected(
    small_cfg: AppConfig,
    small_data: SyntheticData,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = small_cfg.data.paths.model_copy(
        update={"curated": tmp_path / "curated", "features": tmp_path / "features"}
    )
    cfg = small_cfg.model_copy(update={"data": small_cfg.data.model_copy(update={"paths": paths})})
    store = CuratedStore(cfg.curated_dir)
    store.write(small_data.prices, small_data.macro)
    ds, fb = assemble(small_data.prices, small_data.macro, cfg, small_data.sessions)
    save_dataset(ds, fb, cfg, store.data_hash())
    load_dataset(cfg)
    with monkeypatch.context() as mp:
        mp.setattr(dataset_mod, "source_hash", lambda: "other")
        with pytest.raises(StaleFeaturesError, match="code changed"):
            load_dataset(cfg)
    store.write(small_data.prices.with_columns(pl.col("close") * 1.01), small_data.macro)
    with pytest.raises(StaleFeaturesError, match="data changed"):
        load_dataset(cfg)


def test_shuffle_keeps_nulls_and_dtypes() -> None:
    df = pl.DataFrame(
        {
            "date": [dt.date(2020, 1, 3)] * 3 + [dt.date(2020, 1, 10)] * 3,
            "ticker": ["A", "B", "C"] * 2,
            "fwd_ret": [0.1, None, 0.3, 0.1, 0.2, 0.3],
            "fwd_xs_ret": [0.1, None, 0.3, 0.1, 0.2, 0.3],
            "fwd_grade": pl.Series([0, None, 2, 0, 1, 2], dtype=pl.Int32),
        }
    )
    out = _shuffle_labels(df, seed=0)
    assert out.schema == df.schema
    assert out["fwd_ret"].null_count() == 1 and not out["fwd_ret"].is_nan().any()


def test_trial_sharpes_skip_sanity_runs_and_repeats(tmp_path: Path) -> None:
    log = TrialLog(tmp_path)
    for run, shuffled, sr in (("a", False, 0.1), ("a", False, 0.1), ("s", True, 0.9)):
        log.log(
            "strategy",
            run,
            strategy="opt_xgb",
            is_baseline=False,
            config_hash="h",
            sr_per_period=sr,
            shuffle_labels=shuffled,
        )
    assert log.strategy_srs() == [0.1]
    assert log.count("strategy") == 3  # the log itself keeps every row
