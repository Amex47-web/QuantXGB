"""Size, power and definitions of the pre-registered tests, on synthetic data only."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from quantxgb.evaluation.hypothesis_tests import (
    evaluate_h1_h3,
    ewc_test,
    ic_series,
    regime_contrast,
    tail_loss_vs_vol_baseline,
)
from quantxgb.validation.splits import Fold

N, T = 20, 300
DATES = [dt.date(2015, 1, 2) + dt.timedelta(weeks=i) for i in range(T)]


def _panel(seed: int, skill: float = 0.0, premium: float = 0.0, tilt: float = 0.0):  # type: ignore[no-untyped-def]
    """Assets with different vols; ``premium`` pays volatile assets, ``tilt`` makes the xgb
    score favour them, ``skill`` puts genuine foresight into the score."""
    rng = np.random.default_rng(seed)
    vol = np.tile(np.linspace(0.02, 0.4, N), (T, 1))
    eps = rng.standard_normal((T, N))
    fwd = vol * (premium + eps) * math.sqrt(20 / 252)
    score = tilt * np.log(vol) + skill * eps + rng.standard_normal((T, N))
    mom = rng.standard_normal((T, N))
    base = pl.DataFrame(
        {
            "date": np.repeat(np.array(DATES, dtype="datetime64[D]"), N),
            "ticker": [f"A{i:02d}" for i in range(N)] * T,
            "fwd_ret": fwd.ravel(),
            "fwd_xs_ret": (fwd - fwd.mean(axis=1, keepdims=True)).ravel(),
        }
    ).with_columns(pl.col("date").cast(pl.Date))
    feats = base.select("date", "ticker").with_columns(
        pl.Series("mom_12_1", mom.ravel()),
        pl.Series("vol_60", vol.ravel()),
        pl.Series("beta_mkt_252", (vol * 3 + rng.normal(0, 0.1, vol.shape)).ravel()),
    )
    preds = pl.concat(
        [
            base.with_columns(pl.lit(m).alias("model"), pl.Series("score", s.ravel()))
            for m, s in (("xgb", score), ("momentum", mom))
        ]
    )
    return preds, feats, base


def test_ewc_size_under_overlapping_labels() -> None:
    rng = np.random.default_rng(0)
    e = rng.standard_normal((2000, 603))
    x = e[:, 3:] + e[:, 2:-1] + e[:, 1:-2] + e[:, :-3]  # MA(3), like weekly 20-session labels
    res = [ewc_test(r) for r in x]
    assert res[0]["nu"] == 28
    assert 0.03 < np.mean([r["p_greater"] < 0.05 for r in res]) < 0.075


def test_partial_ic_finds_skill_but_not_a_volatility_tilt() -> None:
    regimes = pl.DataFrame({"date": DATES, "vol_state": ["high_vol", "normal_vol"] * (T // 2)})
    skilled = evaluate_h1_h3(*_panel(1, skill=0.5)[:2], regimes, "xgb")
    assert skilled["partial_ic"]["xgb"]["t"] > 4
    assert skilled["paired_ic"]["xgb_minus_momentum"]["t"] > 4
    tilted = evaluate_h1_h3(*_panel(2, premium=0.5, tilt=3.0)[:2], regimes, "xgb")
    assert tilted["paired_ic"]["xgb_minus_momentum"]["t"] > 4  # looks like skill ...
    assert abs(tilted["partial_ic"]["xgb"]["t"]) < 2.5  # ... but is only a risk tilt
    assert tilted["score_tilt"]["xgb"]["corr_vol"] > 0.5
    assert skilled["partial_ic"]["momentum"]["mean"] == 0.0  # spanned by its own control


def test_constant_scores_count_as_zero_ic() -> None:
    preds, feats, _ = _panel(3, skill=1.0)
    flat = preds.with_columns(
        pl.when((pl.col("model") == "xgb") & (pl.col("date") < DATES[T // 2]))
        .then(1.0)
        .otherwise(pl.col("score"))
        .alias("score")
    )
    s = ic_series(flat, feats).filter(pl.col("model") == "xgb").sort("date")
    assert s.height == T
    assert (s["ic"][: T // 2] == 0).all() and (s["partial_ic"][: T // 2] == 0).all()


def test_regime_contrast_is_the_difference_in_means() -> None:
    rng = np.random.default_rng(4)
    high = rng.random(500) < 0.2
    x = rng.standard_normal(500) - 1.0 * high
    r = regime_contrast(x, high)
    assert r["mean"] == pytest.approx(x[high].mean() - x[~high].mean())
    assert r["t"] < -4
    assert math.isnan(regime_contrast(x, np.zeros(500, dtype=bool))["mean"])


@pytest.mark.parametrize(("widen", "sign"), [(1.0, 0), (3.0, 1)])
def test_tail_loss_against_vol_scaled_baseline(widen: float, sign: int) -> None:
    _, feats, base = _panel(5)
    dev = base.join(feats, on=["date", "ticker"]).with_columns(pl.col("date").alias("label_end"))
    cut = DATES[T // 2]
    fold = Fold(0, DATES[0], cut, DATES[-1], cut)
    s = pl.col("vol_60") * math.sqrt(20 / 252)
    q = (
        dev.filter(pl.col("date") >= cut)
        .with_columns(
            (-1.645 * widen * s).alias("q05"),
            (1.645 * widen * s).alias("q95"),
            pl.lit(0).alias("fold"),
        )
        .select("date", "ticker", "fwd_ret", "q05", "q95", "fold")
    )
    r = tail_loss_vs_vol_baseline(q, dev, [fold], 20)
    if sign:  # needlessly wide quantiles must lose clearly
        assert r["t"] > 4 and r["left_tail_breach_rate"] < 0.01
    else:  # the true quantiles match the baseline
        assert abs(r["mean"]) < 0.01 and 0.03 < r["left_tail_breach_rate"] < 0.07
