"""Pre-registered tests of H1, H2 and H3 (research/hypothesis_proposal.md).

Every statistic is a mean over decision dates tested with the equal-weighted cosine (EWC)
long-run variance of Lazarus, Lewis, Stock & Watson (2018), because 20-session labels
sampled weekly overlap and make the per-date series serially correlated:

    nu    = floor(0.4 * T^(2/3))
    L_j   = sqrt(2/T) * sum_t cos(pi * j * (t - 1/2) / T) * (x_t - xbar),  j = 1..nu
    Omega = mean_j L_j^2,   se = sqrt(Omega / T),   t = xbar / se  ~  Student-t(nu)

* H1: partial rank IC of the score given 12-1 momentum, volatility and beta, and the paired
  IC difference against each baseline.
* H2: volatility-normalised pinball loss against a volatility-scaled empirical quantile.
* H3: mean IC on high-volatility dates minus mean IC on all other dates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata
from scipy.stats import t as student_t

from quantxgb.validation.splits import Fold

ALPHA = 0.05
MIN_ASSETS = 12
MIN_DATES = 30
MOMENTUM, VOL, BETA = "mom_12_1", "vol_60", "beta_mkt_252"
CONTROLS = [MOMENTUM, VOL, BETA]
TAILS = (0.05, 0.95)


def ewc_test(x: np.ndarray, alpha: float = ALPHA) -> dict[str, float]:
    """Mean of a serially correlated series with an EWC standard error.

    ``p_greater`` is the one-sided p-value for mean > 0; the interval is the matching
    two-sided (1 - 2*alpha) interval; ``mde_80`` is the effect detectable with 80% power.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    keys = ("mean", "se", "t", "p_greater", "ci_low", "ci_high", "mde_80")
    if n < MIN_DATES:
        return {**dict.fromkeys(keys, float("nan")), "nu": 0, "n_dates": n}
    nu = max(1, math.floor(0.4 * n ** (2 / 3)))
    j = np.arange(1, nu + 1)[:, None]
    grid = np.arange(1, n + 1)[None, :] - 0.5
    proj = math.sqrt(2.0 / n) * (np.cos(np.pi * j * grid / n) @ (x - x.mean()))
    se = math.sqrt(float(np.mean(proj**2)) / n)
    mean = float(x.mean())
    crit = float(student_t.ppf(1 - alpha, nu))
    t = mean / se if se > 0 else float("nan")
    return {
        "mean": mean,
        "se": se,
        "t": t,
        "p_greater": float(student_t.sf(t, nu)),
        "ci_low": mean - crit * se,
        "ci_high": mean + crit * se,
        "mde_80": (crit + float(student_t.ppf(0.8, nu))) * se,
        "nu": nu,
        "n_dates": n,
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; 0 if either side is constant (no ranking = no skill)."""
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 1e-12 else 0.0


def ic_series(
    predictions: pl.DataFrame, features: pl.DataFrame, extra_controls: tuple[str, ...] = ()
) -> pl.DataFrame:
    """Per (date, model): rank IC and partial rank IC given momentum, vol and beta.

    Partial IC = correlation of the OLS residuals of rank(score) and rank(fwd_xs_ret) on
    [1, rank(mom_12_1), log(vol_60), beta_mkt_252, rank(extra controls)...]. All models are
    evaluated on identical rows; a constant score counts as IC = 0 and is never dropped.
    ``extra_controls`` names other models whose scores are added as controls.
    """
    models = sorted(predictions["model"].unique().to_list())
    wide = (
        predictions.filter(pl.col("fwd_xs_ret").is_not_null())
        .pivot(on="model", index=["date", "ticker", "fwd_xs_ret"], values="score")
        .join(features.select("date", "ticker", *CONTROLS), on=["date", "ticker"], how="left")
    )
    num = [*models, *CONTROLS]
    wide = wide.filter(
        pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in num])
        & (pl.col(VOL) > 0)
    ).sort("date", "ticker")
    rows: list[dict[str, Any]] = []
    for (date,), g in wide.group_by(["date"], maintain_order=True):
        if g.height < MIN_ASSETS:
            continue
        y = rankdata(g["fwd_xs_ret"].to_numpy())
        base = [
            np.ones(g.height),
            rankdata(g[MOMENTUM].to_numpy()),
            np.log(g[VOL].to_numpy()),
            g[BETA].to_numpy(),
        ]
        for m in models:
            s = g[m].to_numpy()
            others = [rankdata(g[c].to_numpy()) for c in extra_controls if c != m]
            design = np.column_stack(base + others)
            r = rankdata(s)
            resid = np.column_stack([r, y])
            resid = resid - design @ np.linalg.lstsq(design, resid, rcond=None)[0]
            # a score spanned by the controls leaves rounding noise, not information
            spanned = float(resid[:, 0] @ resid[:, 0]) < 1e-9 * max(float(r @ r), 1.0)
            rows.append(
                {
                    "date": date,
                    "model": m,
                    "ic": _corr(r, y),
                    "partial_ic": 0.0 if spanned else _corr(resid[:, 0], resid[:, 1]),
                    "corr_vol": _corr(r, rankdata(g[VOL].to_numpy())),
                    "corr_beta": _corr(r, rankdata(g[BETA].to_numpy())),
                    "distinct_scores": int(np.unique(s).size),
                }
            )
    schema = {
        "date": pl.Date,
        "model": pl.String,
        "ic": pl.Float64,
        "partial_ic": pl.Float64,
        "corr_vol": pl.Float64,
        "corr_beta": pl.Float64,
        "distinct_scores": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def regime_contrast(x: np.ndarray, high: np.ndarray) -> dict[str, float]:
    """Mean of x where ``high`` minus mean elsewhere, EWC-tested on its influence series."""
    x, high = np.asarray(x, dtype=float), np.asarray(high, dtype=bool)
    p = float(high.mean()) if high.size else 0.0
    n_high = int(high.sum())
    if n_high < MIN_DATES or high.size - n_high < MIN_DATES:
        return {**ewc_test(np.array([])), "n_dates": int(high.size), "n_high": n_high}
    hi, lo = x[high].mean(), x[~high].mean()
    influence = np.where(high, (x - hi) / p, -(x - lo) / (1 - p)) + (hi - lo)
    return {**ewc_test(influence), "n_high": n_high}


def evaluate_h1_h3(
    predictions: pl.DataFrame, features: pl.DataFrame, regimes: pl.DataFrame, xgb: str
) -> dict[str, Any]:
    """H1 (partial IC, paired IC differences) and H3 (high-vol minus other dates)."""
    ics = ic_series(predictions, features)
    if ics.height == 0:
        return {}
    ic = ics.pivot(on="model", index="date", values="ic").sort("date")
    par = ics.pivot(on="model", index="date", values="partial_ic").sort("date")
    models = [c for c in ic.columns if c != "date"]
    out: dict[str, Any] = {
        "xgb_model": xgb,
        "controls": CONTROLS,
        "partial_ic": {m: ewc_test(par[m].to_numpy()) for m in models},
        "paired_ic": {
            f"{xgb}_minus_{m}": ewc_test((ic[xgb] - ic[m]).to_numpy()) for m in models if m != xgb
        },
        "score_tilt": {
            str(m[0]): {
                "corr_vol": float(np.mean(g["corr_vol"].to_numpy())),
                "corr_beta": float(np.mean(g["corr_beta"].to_numpy())),
                "median_distinct_scores": float(np.median(g["distinct_scores"].to_numpy())),
            }
            for m, g in ics.group_by(["model"], maintain_order=True)
        },
    }
    if "ridge" in models:
        beyond = ic_series(predictions, features, extra_controls=("ridge",))
        s = beyond.filter(pl.col("model") == xgb).sort("date")["partial_ic"]
        out["partial_ic_beyond_ridge"] = ewc_test(s.to_numpy())
    years = par.select(pl.col("date").dt.year().alias("y"), pl.col(xgb).alias("v"))
    out["leave_one_year_out"] = {
        str(y): float(np.mean(years.filter(pl.col("y") != y)["v"].to_numpy()))
        for y in sorted(years["y"].unique().to_list())
        if years.filter(pl.col("y") != y).height
    }
    if "vol_state" in regimes.columns:
        j = ic.join(regimes.select("date", "vol_state"), on="date", how="inner").drop_nulls()
        high = (j["vol_state"] == "high_vol").to_numpy()
        out["h3_high_vol_minus_rest"] = {m: regime_contrast(j[m].to_numpy(), high) for m in models}
    return out


def tail_loss_vs_vol_baseline(
    quantiles: pl.DataFrame, dev: pl.DataFrame, folds: list[Fold], horizon: int
) -> dict[str, Any]:
    """H2: normalised tail pinball loss of XGBoost minus a volatility-scaled baseline.

    Baseline: q_a = Q_a(z) * s with s = vol_60 * sqrt(h/252) and Q_a(z) the empirical
    quantile of z = fwd_ret / s over that fold's purged training rows. Losses are divided by
    s so volatile assets do not dominate. Negative mean = XGBoost is better.
    """
    scale = pl.col(VOL) * math.sqrt(horizon / 252)
    lab = quantiles.filter(pl.col("fwd_ret").is_not_null()).join(
        dev.select("date", "ticker", scale.alias("_s")), on=["date", "ticker"], how="left"
    )
    lab = lab.filter(pl.col("_s") > 0)
    parts = []
    for f in folds:
        te = lab.filter(pl.col("fold") == f.index)
        tr = dev.filter(f.train_mask() & (pl.col(VOL) > 0)).select(
            (pl.col("fwd_ret") / scale).alias("z")
        )
        if te.height == 0 or tr.height == 0:
            continue
        z = te["fwd_ret"].to_numpy() / te["_s"].to_numpy()
        diff = np.zeros(te.height)
        for a in TAILS:
            col = f"q{round(a * 100):02d}"
            for sign, q in (
                (1.0, te[col].to_numpy() / te["_s"].to_numpy()),
                (-1.0, np.full(te.height, float(np.quantile(tr["z"].to_numpy(), a)))),
            ):
                diff += sign * np.maximum(a * (z - q), (a - 1) * (z - q)) / len(TAILS)
        parts.append(
            te.select("date", (pl.col("fwd_ret") < pl.col("q05")).alias("breach")).with_columns(
                pl.Series("diff", diff)
            )
        )
    if not parts:
        return {}
    allp = pl.concat(parts)
    per_date = allp.group_by("date").agg(pl.col("diff").mean()).sort("date")
    res = ewc_test(per_date["diff"].to_numpy())
    res["p_less"] = 1.0 - res["p_greater"]
    res["left_tail_breach_rate"] = float(np.mean(allp["breach"].to_numpy()))
    return res
