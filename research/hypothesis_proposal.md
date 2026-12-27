# Hypothesis proposal (pre-registration draft)

**Status:** proposed on 2026-12-27, before any model was trained on real data (the trial log is
empty). Drafted by Claude Code from published evidence. The owner accepts, edits or rejects it,
copies the accepted text into `research_spec.md` section 1, and freezes the configs.

No relationship between features and returns was measured on the project's data while writing this.

## 1. Hypotheses

**H1 (the only confirmatory claim).** Over the walk-forward test dates (2013-04 to 2024-09), the
XGBoost ranker orders the 20 ETFs' next-20-session returns using information that is *not already
contained* in 12-1 momentum, 60-day volatility and 252-day beta, and it ranks better than 12-1
momentum on its own.

*Null, presumed true:* the ranker adds nothing beyond those three.

**H2 (secondary).** XGBoost 5% and 95% return quantiles have lower out-of-sample pinball loss than
a simple volatility-scaled quantile. Beating the pooled unconditional quantile does not count,
because that baseline ignores that EEM is riskier than SHY.

**H3 (secondary).** Ranking skill is lower on high-volatility dates (`vix_pct_252` above the
training-window 80th percentile) than on all other dates.

**Expected result.** Inconclusive or negative is the most likely outcome. My judgement, not an
estimate from data, is roughly a 10% chance that H1 is fully supported. A clean negative is a valid
deliverable (PRD section 4.1).

## 2. Why this hypothesis

| Evidence | Finding | Direction |
|---|---|---|
| [Blitz & van Vliet 2008](https://repub.eur.nl/pub/12598/ERS-2008-033-F&A.pdf) | 12-1 momentum across 12 asset classes, 1986-2007: 7.9% a year, t = 2.82. The 1974-86 pre-sample was not significant (t = 0.92) | For |
| [Goyal & Jegadeesh 2018](https://academic.oup.com/rfs/article/31/5/1784/4636242) (2015 working-paper numbers) | Momentum works when asset classes are pooled; mostly insignificant within equity or within bond indices | For, between classes |
| [Ilmanen et al. 2021](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JOIM_How-Do-Factor-Premia-Vary-Over-Time.pdf) | All-class momentum Sharpe 1.04 in the original sample, 0.78 after 1989 | For, weaker |
| [Tse 2015](https://www.sciencedirect.com/science/article/pii/S106294081500042X) | No significant cross-sectional momentum in country and US sector ETFs | Against |
| [McBride, Sarno, Yuan & Zinna 2026](https://www.bayes.citystgeorges.ac.uk/__data/assets/pdf_file/0003/1017093/Value-and-Momentum-Leftovers-002-September-2026-final.pdf) | Value *plus* momentum Sharpe fell from 1.70 (1983-2008) to 0.13 (2008-2023) | Against |
| [Cakici & Zaremba 2024](https://www.sciencedirect.com/science/article/pii/S1057521924005015) | 71 country markets: rank correlation 0.063 for OLS and 0.059 for boosted trees | Against trees beating linear |
| [Shen & Xiu 2025](https://www.nber.org/system/files/working_papers/w33421/w33421.pdf) | With weak signals, ridge beats a zero forecast and boosted trees do not | Against trees |
| [Poh, Roberts & Zohren 2022](https://arxiv.org/html/2208.09968v3) | LambdaMART on 10 assets: Sharpe 0.456 ± 0.546 before costs, 0.153 at 10 bps | Against, noisy |
| [Daniel & Moskowitz 2016](http://www.kentdaniel.net/papers/published/mom12.pdf) | Momentum crashes follow market stress | For H3 |

Slow momentum across asset classes is the best-supported effect at this horizon, so H1 asks whether
the model adds anything *to it*. If trees do help, the likeliest route is an interaction, such as
trusting momentum less in stressed markets.

**Why H1 controls for volatility and beta.** In a rising market, a model that simply prefers risky
assets appears to beat momentum. The default `rank:ndcg` objective has that bias: on synthetic data
with no signal at all, its scores had an average 0.91 rank correlation with volatility (10 seeds).

## 3. Tests and decision rules

All tests are in `src/quantxgb/evaluation/hypothesis_tests.py` and are written to `metrics.json` and
`report.md` by every training run. Each is a mean over weekly dates with an equal-weighted cosine
standard error ([Lazarus et al. 2018](https://discovery.ucl.ac.uk/10160486/1/har_JBES_v8.pdf)),
which allows for overlapping 20-session labels. Tests are one-sided at 5%; with 600 dates the
critical t is 1.70.

**H1 primary statistic:** the mean partial rank IC of the XGBoost score, controlling for
rank(`mom_12_1`), log(`vol_60`) and `beta_mkt_252`. Apply the first rule that matches:

| Verdict | Rule |
|---|---|
| Supported | Partial IC significant, **and** mean IC of XGBoost minus momentum above 0 |
| Adds information only | Partial IC significant, but the IC difference is 0 or below |
| Risk tilt, not skill | IC difference significant, but partial IC is not |
| Rejected | Upper end of the 90% interval for partial IC is below 0.02 |
| Inconclusive | Anything else |

**Economic gate.** PRD H1 also says the edge survives costs. That is claimed only if H1 is supported
and `opt_xgb_ndcg` at 10 bps has both a higher CAGR and a higher Sharpe than `opt_momentum` and
`equal_weight`. This is a sign check: 11.5 years can only detect an information ratio near 0.73.

**Machine-learning claim.** Credit XGBoost rather than the features only if H1 is supported and the
partial IC beyond ridge is also significant.

**H2** is supported if the loss difference is significantly below 0 and actual returns fall below
the 5% quantile 2.5% to 7.5% of the time. **H3** is supported if the XGBoost contrast is
significantly below 0. H2 and H3 are Holm-adjusted together.

## 4. What this design can detect

These figures come from synthetic simulations; real standard errors will be known only after the run.

| Quantity | Value |
|---|---|
| Standard error of mean partial IC | about 0.019 to 0.022 |
| Smallest effect detected 80% of the time | about 0.047 to 0.056 |
| Chance of detecting a true partial IC of 0.03 | about 37% to 47% |
| H3 contrast detectable 80% of the time | about 0.11 to 0.18 |

Published ICs for comparable small cross-sections are around 0.06, so a real but modest edge could
easily be missed. "Inconclusive" must be reported as exactly that.

## 5. Kill criteria

1. **Sanity run:** any fitted model has |mean IC| above 0.028 with shuffled labels. Stop and debug.
2. **Too good:** XGBoost mean IC above 0.10. Treat it as a suspected leak and audit before reporting.
3. **H1 not supported:** no tuning, new features, new objective, new horizon or new seed on these
   dates to rescue it.
4. **Fragile:** partial IC changes sign when any single year is left out. Downgrade to inconclusive.
5. **Budget:** at most two trained configurations (E1 and E2). Anything further is exploratory.
6. **Holdout:** used once, as a consistency check. With about 105 weekly dates it cannot confirm or
   rescue H1.

## 6. Experiment plan

| Id | Purpose | Counts as a trial |
|---|---|---|
| E0 | Shuffled labels; every IC must be near 0 | No |
| E1 | The confirmatory run for H1, H2 and H3 | Yes |
| E2 | Without macro and regime features. Run only if H1 is supported | Yes |

```bash
uv run quantxgb train --shuffle-labels --hypothesis "E0 sanity: labels shuffled within dates; every fitted model must have |mean IC| <= 0.028"

uv run quantxgb train --hypothesis "E1 confirmatory H1: mean partial rank IC of XGBoost given 12-1 momentum, vol_60 and beta_mkt_252 is above 0 (EWC t-test, one-sided 5%) and mean IC exceeds 12-1 momentum. H2: tail pinball loss below the vol-scaled baseline. H3: IC lower on high-vol dates. Rules: research/hypothesis_proposal.md"

uv run quantxgb train --drop-family macro --drop-family regime --hypothesis "E2 ablation: removing macro and regime features does not reduce mean partial IC"
```

## 7. Decisions for the owner before freezing

| Decision | Now | Recommendation | Why |
|---|---|---|---|
| Ranker gain (`model.yaml`, `ranker.params`) | not set | Add `ndcg_exp_gain: 0` | Cuts the no-signal volatility bias from 0.91 to 0.24 in the synthetic check. Write `0`, not `false`, which makes XGBoost fail |
| NFCI (`features.yaml`) | included | Drop it, or keep and disclose | Missing for the first 19% of development rows |
| Macro lag (`data.yaml`) | 1 session | Keep 1 and document | FRED daily series post after the close of the next session, so decisions must be made that evening. A lag of 2 is the conservative choice |
| Newey-West lags (`validation.yaml`) | null (gives 4) | 8 | Four lags reject too often with overlapping labels. Affects secondary output only |
| Dividend corrections | 7 applied | Approve `data_corrections.csv` | Five rows match the fund sponsor; the two QQQ rows rest on a third-party site |
| Everything else | as configured | No change | No evidence strong enough to justify one |

## 8. Known gaps

- This draft combines two of three planned independent proposals. The third, the judging step and
  the final red-team review did not finish.
- Backtest-stage issues in `limitations.md` should be fixed before relying on portfolio results.
